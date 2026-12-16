"""
Web API for the RaSa chatbot, used by the chat widget on brahmavidya.co.in.

    uvicorn api:app --host 0.0.0.0 --port 7860

Endpoints
    GET  /health     is the bot up? which retrieval mode?
    GET  /meta       filter lists and starter questions for the widget
    POST /chat       {"question": "...", "history": [{"role","content"}...], "language": ""}
                     streams NDJSON lines:
                       {"type":"sources","ai":true|false,"sources":[...]}   always first, from the
                           free search; each source carries "quote" (its best 1-2 sentences for the
                           question) and "marks" ([start,end] spans of matched words in the quote)
                       {"type":"delta","text":"..."}   (many) the AI summary, only when the AI answers
                       {"type":"fallback","message":"..."}  no AI summary this time; the passages stand
                       {"type":"done"} | {"type":"error","message":"..."}
    POST /feedback   {"question","answer","rating":"up|down|","comment"}
    GET  /feedback?token=ADMIN_TOKEN   download the saved feedback (JSON lines)

Settings (environment variables / Space secrets)
    GEMINI_API_KEY   optional. Without it RaSa answers with passages only (free, no AI).
                     With it, an AI summary is written above the passages. Never put it in the repo.
    AI_ANSWERS       set to "off" to use passages only even when a key is present
    ALLOWED_ORIGINS  comma separated; default: brahmavidya.co.in + GitHub Pages preview + localhost
    RATE_PER_MIN     questions per visitor per minute (default 6)
    RATE_PER_DAY     questions per visitor per day (default 80)
    ADMIN_TOKEN      lets you download feedback; leave empty to switch that off
    FEEDBACK_FILE    where feedback is appended (default feedback.jsonl; use /data/... on a Space with storage)
    CHAT_MODEL       Gemini model for answers (default from rag_engine)
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

import re

from google.genai import types as gtypes

from rag_engine import DEFAULT_CHAT_MODEL, SYSTEM_INSTRUCTION, RaSaRAG, _TOKEN_RE, _fold_diacritics, tokenize

ORIGINS = [
    o.strip()
    for o in os.environ.get(
        "ALLOWED_ORIGINS",
        "https://brahmavidya.co.in,https://www.brahmavidya.co.in,https://rsnk21.github.io,"
        "http://localhost:8000,http://127.0.0.1:8000",
    ).split(",")
    if o.strip()
]
RATE_PER_MIN = int(os.environ.get("RATE_PER_MIN", "6"))
RATE_PER_DAY = int(os.environ.get("RATE_PER_DAY", "80"))
ADMIN_TOKEN = os.environ.get("ADMIN_TOKEN", "")
FEEDBACK_FILE = os.environ.get("FEEDBACK_FILE", "feedback.jsonl")
CHAT_MODEL = os.environ.get("CHAT_MODEL", DEFAULT_CHAT_MODEL)
GEMINI_KEY = os.environ.get("GEMINI_API_KEY") or os.environ.get("GEMINI_KEY") or ""
AI_WANTED = bool(GEMINI_KEY) and os.environ.get("AI_ANSWERS", "on").lower() != "off"
AI_PAUSE_SECONDS = int(os.environ.get("AI_PAUSE_SECONDS", "900"))  # rest after a quota error
SHOW_PASSAGES = 6
TOP_K = 8
MAX_Q = 1200        # characters in one question
MAX_TURNS = 6       # earlier messages sent back for follow-ups
MAX_TURN_CHARS = 2500

STARTERS = [
    {"text": "How does Dr. Sathyanarayana explain the 22 śrutis?", "lang": "en"},
    {"text": "How should gamakas be sung in voice training?", "lang": "en"},
    {"text": "ಶ್ರೀವಿದ್ಯೆಯಲ್ಲಿ ಬಹಿರ್ಯಾಗ, ಅಂತರ್ಯಾಗ, ಮಹಾಯಾಗಗಳ ವ್ಯತ್ಯಾಸವೇನು?", "lang": "kn"},
    {"text": "Who was Dr. R. Sathyanarayana?", "lang": "en"},
]

app = FastAPI(title="RaSa chatbot API", docs_url=None, redoc_url=None)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
    max_age=86400,
)

_rag: RaSaRAG | None = None
_rag_lock = threading.Lock()
_dense_ok = True  # flips to False if the embedding model cannot load; BM25 still works


def rag() -> RaSaRAG:
    global _rag
    if _rag is None:
        with _rag_lock:
            if _rag is None:
                # The search side needs no key; a placeholder keeps the engine happy without one.
                _rag = RaSaRAG(api_key=GEMINI_KEY or "no-key", chat_model=CHAT_MODEL)
    return _rag


@app.on_event("startup")
def _warm() -> None:
    """Load the corpus and the embedding model before the first visitor arrives."""
    global _dense_ok
    try:
        r = rag()
        if r.has_dense_index:
            try:
                r._embed_query("śruti")
            except Exception as exc:  # model download failed etc.
                _dense_ok = False
                print(f"[warn] dense retrieval off, using keyword search only: {exc}")
    except Exception as exc:
        print(f"[error] could not load the RAG engine: {exc}")


# ---------- simple per-visitor rate limit (memory only; fine for one small server) ----------
_hits: dict[str, deque] = defaultdict(deque)
_hits_lock = threading.Lock()


def _visitor(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")
    return (fwd.split(",")[0].strip() if fwd else "") or (request.client.host if request.client else "?")


def _check_rate(ip: str) -> str | None:
    now = time.time()
    with _hits_lock:
        q = _hits[ip]
        while q and now - q[0] > 86400:
            q.popleft()
        last_min = sum(1 for t in q if now - t < 60)
        if last_min >= RATE_PER_MIN:
            return "You are asking very fast. Please wait a minute and ask again."
        if len(q) >= RATE_PER_DAY:
            return "You have reached today's limit of questions. Please come back tomorrow."
        q.append(now)
    return None


# ---------- models ----------
class Turn(BaseModel):
    role: str
    content: str


class ChatIn(BaseModel):
    question: str = Field(..., min_length=1)
    history: list[Turn] = []
    languages: list[str] = []
    categories: list[str] = []


class FeedbackIn(BaseModel):
    question: str = ""
    answer: str = ""
    rating: str = ""
    comment: str = ""
    page: str = ""


def _line(obj: dict) -> str:
    return json.dumps(obj, ensure_ascii=False) + "\n"



# ---------- the free half: best sentences from each passage ----------
_SENT_SPLIT = re.compile(r"(?<=[.!?\u0964\u0965])\s+|\n+")


# Question and function words: never highlighted, never used to pick the sentence.
_STOP = set("""
a an and are as at be been being but by can could did do does dr explain for from give had has have he her
his how i in into is it its me more most much my no not of on or our please say says she should so some
such tell than that the their them then there these they this those to us was we were what when where which
who whom why will with would you your about between according also any many many other each describe
discuss mean means meaning
ಮತ್ತು ಏನು ಎಂದರೇನು ಯಾವುದು ಯಾವ ಹೇಗೆ ಏಕೆ ಯಾರು ಎಷ್ಟು ಇದೆ ಇವೆ ಅಲ್ಲಿ ಇಲ್ಲಿ ಈ ಆ ಒಂದು ಅವರು ಅವರ ಬಗ್ಗೆ
ಕುರಿತು ಹೇಳಿ ತಿಳಿಸಿ ವ್ಯತ್ಯಾಸವೇನು ಎಂಬ ಎಂದು ಆಗಿ ಹಾಗೂ ಅಥವಾ ಇದು ಅದು ಇಲ್ಲ ಏನೇನು
""".split())


def _qterms(query: str) -> set[str]:
    return {t for t in tokenize(query) if len(t) > 1 and t not in _STOP}


def _term_hit(tok: str, terms: set[str]) -> str | None:
    """Exact match, or a long query word that begins this word (Kannada and Sanskrit endings)."""
    if tok in terms:
        return tok
    for t in terms:
        short, long_ = (t, tok) if len(t) <= len(tok) else (tok, t)
        if len(short) >= 4 and len(long_) - len(short) <= 5 and long_.startswith(short):
            return t
    return None


def best_quote(text: str, terms: set[str], idf: dict[str, float], limit: int = 420) -> tuple[str, list[list[int]]]:
    """Pick the one or two sentences of a passage that carry most of the question's rare words,
    and mark where those words sit. Pure Python, no AI."""
    sents = [x.strip() for x in _SENT_SPLIT.split(text) if x and x.strip()]
    if not sents:
        return "", []
    best_i, best_score = 0, -1.0
    for i, sent in enumerate(sents):
        seen = set()
        for tok in tokenize(sent):
            hit = _term_hit(tok, terms)
            if hit:
                seen.add(hit)
        score = sum(idf.get(t, 1.0) for t in seen)
        if score > best_score:
            best_i, best_score = i, score
    quote = sents[best_i]
    if len(quote) < 170 and best_i + 1 < len(sents):
        quote += " " + sents[best_i + 1]
    if len(quote) > limit:
        cut = quote.rfind(" ", 0, limit)
        quote = quote[: cut if cut > limit * 0.6 else limit].rstrip(" ,;:") + "…"
    if best_i > 0 or (quote[:1].islower()):
        quote = "…" + quote
    marks = []
    for m in _TOKEN_RE.finditer(quote):
        tok = _fold_diacritics(m.group(0).lower())
        if len(tok) > 1 and _term_hit(tok, terms):
            marks.append([m.start(), m.end()])
    return quote, marks


# ---------- AI availability ----------
_ai_paused_until = 0.0


def ai_available() -> bool:
    return AI_WANTED and time.time() >= _ai_paused_until


def _pause_ai(reason: str) -> None:
    global _ai_paused_until
    _ai_paused_until = time.time() + AI_PAUSE_SECONDS
    print(f"[warn] AI summaries paused for {AI_PAUSE_SECONDS}s: {reason[:200]}")


def _follow_up_query(question: str, history: list[dict]) -> str:
    """Without AI, a short follow-up ("and in Kannada music?") borrows words from the last question."""
    if not history or len(tokenize(question)) > 6:
        return question
    last_q = next((h["content"] for h in reversed(history) if h["role"] == "user"), "")
    return f"{question} {last_q}".strip()

# ---------- routes ----------
@app.get("/health")
def health():
    try:
        r = rag()
        return {
            "ok": True,
            "chunks": len(r.chunks),
            "dense": bool(r.has_dense_index and _dense_ok),
            "ai": "on" if ai_available() else ("paused" if AI_WANTED else "off"),
        }
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=503)


@app.get("/meta")
def meta():
    r = rag()
    return {"filters": r.available_filters(), "starters": STARTERS}


@app.post("/chat")
def chat(body: ChatIn, request: Request):
    q = body.question.strip()
    if not q:
        raise HTTPException(400, "Empty question.")
    if len(q) > MAX_Q:
        raise HTTPException(413, f"Please keep the question under {MAX_Q} characters.")
    limited = _check_rate(_visitor(request))
    if limited:
        return JSONResponse({"error": limited}, status_code=429)

    history = [
        {"role": "assistant" if t.role == "assistant" else "user", "content": t.content[:MAX_TURN_CHARS]}
        for t in body.history[-MAX_TURNS:]
        if t.content.strip()
    ]
    r = rag()
    mode = "hybrid" if (r.has_dense_index and _dense_ok) else "bm25"

    def stream():
        use_ai = ai_available()
        try:
            if history and use_ai:
                query = r._rewrite_query(q, history)
            else:
                query = _follow_up_query(q, history)
            passages = r.retrieve(
                query,
                top_k=TOP_K,
                mode=mode,
                languages=body.languages or None,
                categories=body.categories or None,
            )
        except Exception as exc:
            print(f"[error] search: {exc}")
            yield _line({"type": "error", "message": "The search could not run just now. Please try again."})
            return

        terms = _qterms(query)
        sources = []
        for i, p in enumerate(passages, start=1):
            quote, marks = best_quote(p.text, terms, r.bm25.idf)
            sources.append({
                "n": i, "title": p.title, "category": p.category, "language": p.language,
                "voice": p.voice, "text": p.text[:900], "quote": quote, "marks": marks,
            })
        use_ai = use_ai and bool(passages)
        yield _line({"type": "sources", "ai": use_ai, "sources": sources})

        if not passages:
            yield _line({"type": "fallback", "message": "Nothing in his writings matched these words. Try other words, a Sanskrit or Kannada term, or the name of a rāga, tāḷa or text."})
            yield _line({"type": "done"})
            return
        if not use_ai:
            yield _line({"type": "fallback", "message": ""})
            yield _line({"type": "done"})
            return

        wrote = False
        try:
            prompt = r._build_prompt(q, passages, history=history or None)
            ai_stream = r.client.models.generate_content_stream(
                model=r.chat_model,
                contents=prompt,
                config=gtypes.GenerateContentConfig(system_instruction=SYSTEM_INSTRUCTION, temperature=0.2),
            )
            for chunk in ai_stream:
                if chunk.text:
                    wrote = True
                    yield _line({"type": "delta", "text": chunk.text})
            yield _line({"type": "done"})
        except Exception as exc:
            msg = str(exc)
            if any(k in msg for k in ("429", "RESOURCE_EXHAUSTED", "quota", "API_KEY_INVALID", "PERMISSION_DENIED", "403")):
                _pause_ai(msg)
            else:
                print(f"[error] AI summary: {exc}")
            if wrote:
                yield _line({"type": "error", "message": "The summary was cut short. The passages below are complete."})
            else:
                yield _line({"type": "fallback", "message": "The AI summary is resting just now, so here are the passages themselves."})
            yield _line({"type": "done"})

    return StreamingResponse(
        stream(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


_fb_lock = threading.Lock()


@app.post("/feedback")
def feedback(body: FeedbackIn, request: Request):
    if not (body.rating or body.comment.strip()):
        raise HTTPException(400, "Nothing to save.")
    rec = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rating": body.rating[:8],
        "comment": body.comment[:3000],
        "question": body.question[:MAX_Q],
        "answer": body.answer[:6000],
        "page": body.page[:300],
    }
    with _fb_lock:
        os.makedirs(os.path.dirname(FEEDBACK_FILE) or ".", exist_ok=True)
        with open(FEEDBACK_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("[feedback]", json.dumps(rec, ensure_ascii=False)[:500])
    return {"ok": True}


@app.get("/feedback")
def feedback_download(token: str = ""):
    if not ADMIN_TOKEN or token != ADMIN_TOKEN:
        raise HTTPException(403, "Not allowed.")
    if not os.path.exists(FEEDBACK_FILE):
        return PlainTextResponse("")
    with open(FEEDBACK_FILE, encoding="utf-8") as f:
        return PlainTextResponse(f.read(), media_type="application/x-ndjson")
