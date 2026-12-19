"""
RAG Engine for the Padma Shri Mahamahopadhyaya Dr. R. Sathyanarayana Corpus
with Google Gemini as the answering agent.

Supports:
- Full Hybrid Retrieval (dense embeddings in index.npz + pure-Python BM25
  with Unicode/IAST diacritic folding, fused via Reciprocal Rank Fusion).
- Auto-detects whether index.npz was built with local multilingual E5
  (`intfloat/multilingual-e5-small`, 384-dim, zero embedding quota) or
  Gemini embeddings (`gemini-embedding-001`, 768-dim).
- Instant BM25-only fallback if index.npz is not present yet.
- Metadata filtering by category, language (English, Kannada, Sanskrit/Hindi),
  and voice (Dr R Sathyanarayana vs. edited/quoted classical texts).
"""

from __future__ import annotations

import gzip
import json
import math
import os
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Iterator, Optional

import numpy as np
from google import genai
from google.genai import types

DEFAULT_EMBED_MODEL = "intfloat/multilingual-e5-small"
DEFAULT_CHAT_MODEL = "gemini-3.5-flash-lite"

SYSTEM_INSTRUCTION = """You are a scholarly research assistant for the collected works of Padma Shri Mahamahopādhyāya Dr. R. Sathyanarayana (1927–2020), covering Karnataka and Indian musicology, danceology (Bharatanatya, Natyashastra), critical editions of Sanskrit treatises, Srividya tantra, and Vedic Samskaras.

Rules:
1. Ground every claim strictly in the provided corpus excerpts. Do not invent facts, dates, raga/tala definitions, or Sanskrit verses that are not in the excerpts.
2. Cite sources inline using bracketed numbers like [1], [2] matching the excerpt numbers provided.
3. Respect the `Voice` metadata on each excerpt: clearly distinguish Dr. R. Sathyanarayana's own analysis and commentary from original classical treatises he edited or quoted.
4. Respond in the same language as the user's question (English or Kannada). You may draw on excerpts in either language and translate or explain Kannada/Sanskrit passages when answering in English (or vice versa), preserving key technical terms accurately.
5. If the retrieved excerpts do not contain enough information to answer the question, say so clearly and briefly suggest what related topic or work in the corpus might be searched instead.
6. Write in clear, precise, respectful scholarly prose."""

_TOKEN_RE = re.compile(r"[\w\u0C80-\u0CFF\u0900-\u097F]+", re.UNICODE)


def _fold_diacritics(text: str) -> str:
    """Fold Latin diacritics (IAST like śruti -> sruti) while preserving Kannada & Devanagari."""
    out = []
    for ch in text:
        code = ord(ch)
        if 0x0C80 <= code <= 0x0CFF or 0x0900 <= code <= 0x097F:
            out.append(ch)
        else:
            decomp = unicodedata.normalize("NFKD", ch)
            out.append("".join(c for c in decomp if not unicodedata.combining(c)))
    return "".join(out)


def tokenize(text: str) -> list[str]:
    folded = _fold_diacritics(text.lower())
    return [t for t in _TOKEN_RE.findall(folded) if len(t) > 1]


@dataclass
class RetrievedChunk:
    chunk_id: int
    title: str
    category: str
    language: str
    voice: str
    label: str
    text: str
    score: float
    dense_score: Optional[float] = None
    bm25_score: Optional[float] = None


class BM25Index:
    """Lightweight pure-Python BM25 index (no external dependencies)."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.n_docs = len(texts)
        self.doc_freqs: Counter[str] = Counter()
        self.postings: dict[str, list[tuple[int, int]]] = {}
        self.doc_lens = np.zeros(self.n_docs, dtype=np.float32)

        for idx, text in enumerate(texts):
            tokens = tokenize(text)
            self.doc_lens[idx] = len(tokens)
            tf = Counter(tokens)
            for term, freq in tf.items():
                self.doc_freqs[term] += 1
                self.postings.setdefault(term, []).append((idx, freq))

        self.avgdl = float(self.doc_lens.mean()) if self.n_docs else 1.0
        self.idf = {
            term: math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))
            for term, df in self.doc_freqs.items()
        }

    def score_all(self, query: str) -> np.ndarray:
        scores = np.zeros(self.n_docs, dtype=np.float32)
        q_tokens = tokenize(query)
        if not q_tokens:
            return scores
        for term in set(q_tokens):
            postings = self.postings.get(term)
            if not postings:
                continue
            idf = self.idf[term]
            for doc_id, tf in postings:
                dl = self.doc_lens[doc_id]
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
                scores[doc_id] += idf * (tf * (self.k1 + 1.0)) / denom
        return scores


class RaSaRAG:
    """Hybrid-retrieval RAG engine backed by local/Gemini embeddings and Gemini answering."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        chunks_path: Optional[str] = None,
        index_path: str = "index.npz",
        embed_model: Optional[str] = None,
        chat_model: str = DEFAULT_CHAT_MODEL,
    ):
        key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GEMINI_KEY")
        if not key:
            raise ValueError(
                "Missing Gemini API key. Set GEMINI_API_KEY in your environment or pass api_key=..."
            )
        self.client = genai.Client(api_key=key)
        self.chat_model = chat_model
        self._st_model = None

        # Auto-detect chunks.json.gz or chunks.json
        if chunks_path is None:
            for candidate in ("chunks.json.gz", "chunks.json"):
                if os.path.exists(candidate):
                    chunks_path = candidate
                    break
        if not chunks_path or not os.path.exists(chunks_path):
            raise FileNotFoundError(
                "Could not find chunks.json.gz or chunks.json in the working directory."
            )

        if chunks_path.endswith(".gz"):
            with gzip.open(chunks_path, "rt", encoding="utf-8") as f:
                self.chunks: list[dict] = json.load(f)
        else:
            with open(chunks_path, "r", encoding="utf-8") as f:
                self.chunks = json.load(f)

        # Load dense vectors if index.npz exists and auto-detect embedding backend
        self.vecs: Optional[np.ndarray] = None
        self.embed_backend = "none"
        self.embed_model = embed_model or DEFAULT_EMBED_MODEL
        self.embed_dim = 384

        if index_path and os.path.exists(index_path):
            data = np.load(index_path, allow_pickle=False)
            vecs = data["vecs"].astype(np.float32)
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            self.vecs = vecs / norms
            if len(self.vecs) != len(self.chunks):
                raise ValueError(
                    f"Vector count ({len(self.vecs)}) does not match chunk count ({len(self.chunks)}). "
                    "Rebuild index.npz from the same chunks file."
                )
            self.embed_dim = int(self.vecs.shape[1])
            if "model_name" in data:
                self.embed_model = str(data["model_name"].item())
            elif self.embed_dim == 768:
                self.embed_model = "gemini-embedding-001"
            else:
                self.embed_model = DEFAULT_EMBED_MODEL

            if self.embed_model.startswith("gemini-"):
                self.embed_backend = "gemini"
            else:
                self.embed_backend = "sentence_transformers"

        # Build fast BM25 index over title + text
        bm25_docs = [f"{c.get('title', '')} {c.get('text', '')}" for c in self.chunks]
        self.bm25 = BM25Index(bm25_docs)

    @property
    def has_dense_index(self) -> bool:
        return self.vecs is not None

    def available_filters(self) -> dict[str, list[str]]:
        return {
            "categories": sorted({c.get("category", "") for c in self.chunks if c.get("category")}),
            "languages": sorted({c.get("language", "") for c in self.chunks if c.get("language")}),
            "voices": sorted({c.get("voice", "") for c in self.chunks if c.get("voice")}),
        }

    def _embed_query(self, query: str) -> np.ndarray:
        if self.embed_backend == "gemini":
            resp = self.client.models.embed_content(
                model=self.embed_model,
                contents=query,
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_QUERY",
                    output_dimensionality=self.embed_dim,
                ),
            )
            vec = np.array(resp.embeddings[0].values, dtype=np.float32)
        else:
            if self._st_model is None:
                from sentence_transformers import SentenceTransformer

                self._st_model = SentenceTransformer(self.embed_model, device="cpu")  # CPU is enough, and ZeroGPU fakes a GPU
            q_text = f"query: {query}" if "e5" in self.embed_model.lower() else query
            vec = self._st_model.encode(q_text, normalize_embeddings=True)
            vec = np.array(vec, dtype=np.float32)

        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def _build_mask(
        self,
        categories: Optional[list[str]] = None,
        languages: Optional[list[str]] = None,
        voices: Optional[list[str]] = None,
    ) -> np.ndarray:
        mask = np.ones(len(self.chunks), dtype=bool)
        if categories:
            cat_set = set(categories)
            mask &= np.array([c.get("category") in cat_set for c in self.chunks], dtype=bool)
        if languages:
            lang_set = set(languages)
            mask &= np.array([c.get("language") in lang_set for c in self.chunks], dtype=bool)
        if voices:
            voice_set = set(voices)
            mask &= np.array([c.get("voice") in voice_set for c in self.chunks], dtype=bool)
        return mask

    def retrieve(
        self,
        query: str,
        top_k: int = 8,
        mode: str = "hybrid",
        categories: Optional[list[str]] = None,
        languages: Optional[list[str]] = None,
        voices: Optional[list[str]] = None,
        rrf_k: int = 60,
    ) -> list[RetrievedChunk]:
        """Retrieve top-k chunks using hybrid (dense + BM25 RRF), dense, or bm25 search."""
        mask = self._build_mask(categories=categories, languages=languages, voices=voices)
        valid_indices = np.where(mask)[0]
        if len(valid_indices) == 0:
            return []

        use_dense = self.vecs is not None and mode in ("hybrid", "dense")
        use_bm25 = mode in ("hybrid", "bm25") or not self.has_dense_index

        dense_scores = None
        if use_dense:
            q_vec = self._embed_query(query)
            dense_scores = self.vecs @ q_vec

        bm25_scores = self.bm25.score_all(query) if use_bm25 else None

        if use_dense and use_bm25:
            pool = min(100, len(valid_indices))
            dense_valid = dense_scores[valid_indices]
            bm25_valid = bm25_scores[valid_indices]

            top_dense_pos = np.argsort(-dense_valid)[:pool]
            top_bm25_pos = np.argsort(-bm25_valid)[:pool]

            rrf_scores: dict[int, float] = {}
            for rank, pos in enumerate(top_dense_pos, start=1):
                idx = int(valid_indices[pos])
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)
            for rank, pos in enumerate(top_bm25_pos, start=1):
                if bm25_valid[pos] <= 0:
                    continue
                idx = int(valid_indices[pos])
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 0.65 / (rrf_k + rank)

            ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        elif use_dense:
            dense_valid = dense_scores[valid_indices]
            top_pos = np.argsort(-dense_valid)[:top_k]
            ranked = [(int(valid_indices[p]), float(dense_valid[p])) for p in top_pos]
        else:
            bm25_valid = bm25_scores[valid_indices]
            top_pos = np.argsort(-bm25_valid)[:top_k]
            ranked = [
                (int(valid_indices[p]), float(bm25_valid[p]))
                for p in top_pos
                if bm25_valid[p] > 0
            ]

        results = []
        for idx, score in ranked:
            c = self.chunks[idx]
            results.append(
                RetrievedChunk(
                    chunk_id=c.get("id", idx),
                    title=c.get("title", c.get("label", "Untitled")),
                    category=c.get("category", ""),
                    language=c.get("language", ""),
                    voice=c.get("voice", ""),
                    label=c.get("label", ""),
                    text=c.get("text", ""),
                    score=float(score),
                    dense_score=float(dense_scores[idx]) if dense_scores is not None else None,
                    bm25_score=float(bm25_scores[idx]) if bm25_scores is not None else None,
                )
            )
        return results

    def _rewrite_query(self, question: str, history: list[dict]) -> str:
        """Turn a follow-up question into a standalone search query using recent history."""
        if not history:
            return question
        recent = history[-4:]
        convo = "\n".join(f"{m['role'].upper()}: {m['content'][:400]}" for m in recent)
        prompt = (
            "Rewrite the latest user question as a concise, standalone search query for a "
            "corpus on Indian musicology, danceology, Srividya, and Samskaras. "
            "Preserve the user's language and any Sanskrit/Kannada terms. Return ONLY the query.\n\n"
            f"Conversation:\n{convo}\n\nLatest question: {question}"
        )
        try:
            resp = self.client.models.generate_content(
                model=self.chat_model,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.0, max_output_tokens=128),
            )
            rewritten = (resp.text or "").strip()
            return rewritten if rewritten else question
        except Exception:
            return question

    def _build_prompt(
        self,
        question: str,
        passages: list[RetrievedChunk],
        history: Optional[list[dict]] = None,
    ) -> str:
        context_blocks = []
        for i, p in enumerate(passages, start=1):
            header = (
                f"[{i}] Title: {p.title} | Category: {p.category} | "
                f"Language: {p.language} | Voice: {p.voice}"
            )
            context_blocks.append(f"{header}\n{p.text}")
        context = "\n\n---\n\n".join(context_blocks) if context_blocks else "(No matching passages found.)"

        history_block = ""
        if history:
            recent = history[-6:]
            lines = [f"{m['role'].capitalize()}: {m['content']}" for m in recent]
            history_block = "Recent conversation:\n" + "\n".join(lines) + "\n\n"

        return (
            f"{history_block}"
            f"Corpus excerpts:\n{context}\n\n"
            f"User question: {question}\n\n"
            "Answer based strictly on the corpus excerpts above, citing sources as [1], [2], etc."
        )

    def answer(
        self,
        question: str,
        history: Optional[list[dict]] = None,
        top_k: int = 8,
        mode: str = "hybrid",
        categories: Optional[list[str]] = None,
        languages: Optional[list[str]] = None,
        voices: Optional[list[str]] = None,
        model: Optional[str] = None,
        temperature: float = 0.2,
    ) -> tuple[str, list[RetrievedChunk]]:
        search_query = self._rewrite_query(question, history) if history else question
        passages = self.retrieve(
            search_query,
            top_k=top_k,
            mode=mode,
            categories=categories,
            languages=languages,
            voices=voices,
        )
        prompt = self._build_prompt(question, passages, history=history)
        resp = self.client.models.generate_content(
            model=model or self.chat_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=temperature,
            ),
        )
        return (resp.text or "").strip(), passages

    def answer_stream(
        self,
        question: str,
        history: Optional[list[dict]] = None,
        top_k: int = 8,
        mode: str = "hybrid",
        categories: Optional[list[str]] = None,
        languages: Optional[list[str]] = None,
        voices: Optional[list[str]] = None,
        model: Optional[str] = None,
        temperature: float = 0.2,
    ) -> tuple[Iterator[str], list[RetrievedChunk]]:
        search_query = self._rewrite_query(question, history) if history else question
        passages = self.retrieve(
            search_query,
            top_k=top_k,
            mode=mode,
            categories=categories,
            languages=languages,
            voices=voices,
        )
        prompt = self._build_prompt(question, passages, history=history)
        stream = self.client.models.generate_content_stream(
            model=model or self.chat_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=temperature,
            ),
        )

        def _gen() -> Iterator[str]:
            for chunk in stream:
                if chunk.text:
                    yield chunk.text

        return _gen(), passages


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print('Usage: GEMINI_API_KEY=... python rag_engine.py "Your question here"')
        sys.exit(1)
    q = " ".join(sys.argv[1:])
    rag = RaSaRAG()
    print(f"Loaded {len(rag.chunks):,} chunks (dense backend: {rag.embed_backend})\n")
    ans, srcs = rag.answer(q)
    print(ans)
    print("\n--- Sources ---")
    for i, s in enumerate(srcs, start=1):
        print(f"[{i}] {s.title} ({s.category} | {s.language} | {s.voice})")
