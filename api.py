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
    GET  /usage?token=ADMIN_TOKEN      today's AI spending against the daily budget

Settings (environment variables / Space secrets)
    OPENROUTER_API_KEY  optional. With it, OpenRouter writes the AI summary above the passages.
    GEMINI_API_KEY   optional, used when there is no OpenRouter key (direct Gemini).
                     With neither, RaSa answers with passages only (free, no AI). Never put keys in the repo.
    AI_PROVIDER      "openrouter" or "gemini" (default: openrouter when its key is set)
    AI_MODEL         model for the summary (default google/gemini-3.5-flash-lite on OpenRouter)
    AI_PASSAGES      passages sent to the AI (default 5; visitors still see all 8)
    AI_MAX_TOKENS    longest summary in tokens (default 800)
    DAILY_BUDGET_INR AI spending per day in rupees (default 13). When used up, passages only
                     until midnight IST. 0 switches the cap off.
    USD_INR          rupees per US dollar for the budget (default 90)
    PRICE_IN_PER_M / PRICE_OUT_PER_M  USD per million tokens, used only when a cost is not reported
    BUDGET_FILE      where today's spending is kept (default budget.json; use /data/... with Space storage)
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
import re
from datetime import datetime, timedelta, timezone
from typing import Iterator

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from google.genai import types as gtypes
from pydantic import BaseModel, Field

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
OPENROUTER_KEY = os.environ.get("OPENROUTER_API_KEY", "")
# Which service writes the summary. OpenRouter wins when its key is set.
AI_PROVIDER = os.environ.get("AI_PROVIDER", "openrouter" if OPENROUTER_KEY else "gemini").lower()
AI_KEY = OPENROUTER_KEY if AI_PROVIDER == "openrouter" else GEMINI_KEY
AI_MODEL = os.environ.get(
    "AI_MODEL", "google/gemini-3.5-flash-lite" if AI_PROVIDER == "openrouter" else CHAT_MODEL
)
AI_WANTED = bool(AI_KEY) and os.environ.get("AI_ANSWERS", "on").lower() != "off"
AI_PAUSE_SECONDS = int(os.environ.get("AI_PAUSE_SECONDS", "900"))  # rest after a quota error
AI_PASSAGES = int(os.environ.get("AI_PASSAGES", "5"))       # passages sent to the AI (visitors see all TOP_K)
AI_MAX_TOKENS = int(os.environ.get("AI_MAX_TOKENS", "800"))  # caps the cost of one summary
# Daily spending cap. When today's AI cost reaches it, RaSa answers with passages only until
# midnight IST. OpenRouter reports the real cost of each call; the prices below are used only
# when a cost is not reported (direct Gemini, or a visitor who leaves mid-answer).
DAILY_BUDGET_INR = float(os.environ.get("DAILY_BUDGET_INR", "13"))
USD_INR = float(os.environ.get("USD_INR", "90"))
PRICE_IN_PER_M = float(os.environ.get("PRICE_IN_PER_M", "0.30"))    # USD per million input tokens
PRICE_OUT_PER_M = float(os.environ.get("PRICE_OUT_PER_M", "2.50"))  # USD per million output tokens
BUDGET_FILE = os.environ.get("BUDGET_FILE", "budget.json")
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
    """Start the server at once and load the corpus and embedding model in the background.
    (Hosts such as Hugging Face ZeroGPU check the server soon after start-up, so it must not wait.)"""
    _load_budget()
    print(f"[info] AI: {AI_PROVIDER} {AI_MODEL} ({ai_state()}), budget ₹{DAILY_BUDGET_INR:g}/day")
    threading.Thread(target=_load_engine, daemon=True).start()


def _load_engine() -> None:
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


# ---------- daily budget (resets at midnight IST) ----------
_IST = timezone(timedelta(hours=5, minutes=30))
_budget_lock = threading.Lock()
_budget = {"day": "", "usd": 0.0}


def _today() -> str:
    return datetime.now(_IST).strftime("%Y-%m-%d")


def _load_budget() -> None:
    try:
        with open(BUDGET_FILE, encoding="utf-8") as f:
            saved = json.load(f)
        if saved.get("day") == _today():
            _budget.update(day=saved["day"], usd=float(saved.get("usd", 0.0)))
    except (OSError, ValueError, KeyError):
        pass


def spent_today_inr() -> float:
    with _budget_lock:
        if _budget["day"] != _today():
            _budget.update(day=_today(), usd=0.0)
        return _budget["usd"] * USD_INR


def budget_left() -> bool:
    return DAILY_BUDGET_INR <= 0 or spent_today_inr() < DAILY_BUDGET_INR


def _add_spend(usd: float) -> None:
    if usd <= 0:
        return
    with _budget_lock:
        if _budget["day"] != _today():
            _budget.update(day=_today(), usd=0.0)
        _budget["usd"] += usd
        snapshot = dict(_budget)
    try:
        os.makedirs(os.path.dirname(BUDGET_FILE) or ".", exist_ok=True)
        with open(BUDGET_FILE, "w", encoding="utf-8") as f:
            json.dump(snapshot, f)
    except OSError as exc:
        print(f"[warn] could not save the budget file: {exc}")
    if snapshot["usd"] * USD_INR >= DAILY_BUDGET_INR > 0:
        print(f"[warn] daily AI budget of ₹{DAILY_BUDGET_INR:g} used up; passages only until midnight IST")


def _estimate_usd(tokens_in: int, tokens_out: int) -> float:
    return (tokens_in * PRICE_IN_PER_M + tokens_out * PRICE_OUT_PER_M) / 1_000_000


# ---------- AI availability ----------
_ai_paused_until = 0.0


def ai_state() -> str:
    if not AI_WANTED:
        return "off"
    if time.time() < _ai_paused_until:
        return "paused"
    if not budget_left():
        return "budget"
    return "on"


def ai_available() -> bool:
    return ai_state() == "on"


# Errors that mean "no more AI for a while": quota, rate limit, bad key, or (OpenRouter) out of credits.
_QUOTA_SIGNS = ("402", "429", "403", "401", "RESOURCE_EXHAUSTED", "quota", "credits",
                "API_KEY_INVALID", "PERMISSION_DENIED")


def _is_quota_error(msg: str) -> bool:
    return any(k in msg for k in _QUOTA_SIGNS)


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


# ---------- the AI half: one streaming call, OpenRouter or Gemini, with its cost counted ----------
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


class AIError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(f"HTTP {status}: {message}")
        self.status = status


def _openrouter_stream(prompt: str, system: str | None, temperature: float, max_tokens: int) -> Iterator[str]:
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    payload = {
        "model": AI_MODEL,
        "messages": messages,
        "stream": True,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "usage": {"include": True},
    }
    headers = {
        "Authorization": f"Bearer {OPENROUTER_KEY}",
        "HTTP-Referer": "https://brahmavidya.co.in",
        "X-Title": "RaSa chat",
    }
    usage, written, started = None, [], False
    try:
        with httpx.stream("POST", OPENROUTER_URL, json=payload, headers=headers,
                          timeout=httpx.Timeout(90.0, connect=10.0)) as resp:
            if resp.status_code != 200:
                body = resp.read().decode("utf-8", "replace")
                try:
                    body = json.loads(body).get("error", {}).get("message", body)
                except ValueError:
                    pass
                raise AIError(resp.status_code, str(body)[:300])
            started = True  # refused calls cost nothing; from here on they are billed
            for line in resp.iter_lines():
                if not line.startswith("data:"):
                    continue  # keep-alive comments
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                obj = json.loads(data)
                if obj.get("error"):  # e.g. credits run out mid-answer
                    err = obj["error"]
                    raise AIError(int(err.get("code") or 500), str(err.get("message", ""))[:300])
                if obj.get("usage"):
                    usage = obj["usage"]
                for choice in obj.get("choices") or []:
                    text = (choice.get("delta") or {}).get("content")
                    if text:
                        written.append(text)
                        yield text
    finally:
        if usage and usage.get("cost") is not None:
            _add_spend(float(usage["cost"]))
        elif usage:
            _add_spend(_estimate_usd(usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)))
        elif started:  # no usage seen (visitor left, or a mid-answer error): count a rough guess
            _add_spend(_estimate_usd((len(prompt) + len(system or "")) // 3, len("".join(written)) // 3))


def _gemini_stream(prompt: str, system: str | None, temperature: float, max_tokens: int) -> Iterator[str]:
    r = rag()
    tokens_in = tokens_out = 0
    try:
        for chunk in r.client.models.generate_content_stream(
            model=AI_MODEL,
            contents=prompt,
            config=gtypes.GenerateContentConfig(
                system_instruction=system, temperature=temperature, max_output_tokens=max_tokens
            ),
        ):
            meta = getattr(chunk, "usage_metadata", None)
            if meta:
                tokens_in = meta.prompt_token_count or tokens_in
                tokens_out = (meta.candidates_token_count or 0) + (getattr(meta, "thoughts_token_count", 0) or 0)
            if chunk.text:
                yield chunk.text
    finally:
        _add_spend(_estimate_usd(tokens_in or len(prompt) // 3, tokens_out))


def ai_stream(prompt: str, system: str | None = SYSTEM_INSTRUCTION,
              temperature: float = 0.2, max_tokens: int = AI_MAX_TOKENS) -> Iterator[str]:
    fn = _openrouter_stream if AI_PROVIDER == "openrouter" else _gemini_stream
    return fn(prompt, system, temperature, max_tokens)


def _rewrite_query(question: str, history: list[dict]) -> str:
    """Turn a follow-up into a standalone search query (one small AI call, counted in the budget)."""
    convo = "\n".join(f"{m['role'].upper()}: {m['content'][:400]}" for m in history[-4:])
    prompt = (
        "Rewrite the latest user question as a concise, standalone search query for a "
        "corpus on Indian musicology, danceology, Srividya, and Samskaras. "
        "Preserve the user's language and any Sanskrit/Kannada terms. Return ONLY the query.\n\n"
        f"Conversation:\n{convo}\n\nLatest question: {question}"
    )
    try:
        out = "".join(ai_stream(prompt, system=None, temperature=0.0, max_tokens=128)).strip()
        return out or _follow_up_query(question, history)
    except Exception as exc:
        if _is_quota_error(str(exc)):
            _pause_ai(str(exc))
        return _follow_up_query(question, history)

# ---------- routes ----------
@app.get("/health")
def health():
    try:
        r = rag()
        return {
            "ok": True,
            "chunks": len(r.chunks),
            "dense": bool(r.has_dense_index and _dense_ok),
            "ai": ai_state(),  # on | paused | budget | off
        }
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=503)


@app.get("/usage")
def usage(token: str = ""):
    """Today's AI spending, for the owner only."""
    if not ADMIN_TOKEN or token != ADMIN_TOKEN:
        raise HTTPException(403, "Not allowed.")
    return {
        "day": _today(),
        "spent_inr": round(spent_today_inr(), 2),
        "budget_inr": DAILY_BUDGET_INR,
        "provider": AI_PROVIDER,
        "model": AI_MODEL,
        "ai": ai_state(),
    }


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
                query = _rewrite_query(q, history)
                use_ai = ai_available()  # the rewrite may have used up the budget or hit a quota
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
            # The AI reads only the best few passages; [1]..[AI_PASSAGES] match the first sources shown.
            prompt = r._build_prompt(q, passages[:AI_PASSAGES], history=history or None)
            for text in ai_stream(prompt):
                wrote = True
                yield _line({"type": "delta", "text": text})
            yield _line({"type": "done"})
        except Exception as exc:
            msg = str(exc)
            if _is_quota_error(msg):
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
