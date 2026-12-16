"""
Web API for the RaSa chatbot, used by the chat widget on brahmavidya.co.in.

    uvicorn api:app --host 0.0.0.0 --port 7860

Endpoints
    GET  /health     is the bot up? which retrieval mode?
    GET  /meta       filter lists and starter questions for the widget
    POST /chat       {"question": "...", "history": [{"role","content"}...], "language": ""}
                     streams NDJSON lines:
                       {"type":"sources","sources":[...]}
                       {"type":"delta","text":"..."}   (many)
                       {"type":"done"} | {"type":"error","message":"..."}
    POST /feedback   {"question","answer","rating":"up|down|","comment"}
    GET  /feedback?token=ADMIN_TOKEN   download the saved feedback (JSON lines)

Settings (environment variables / Space secrets)
    GEMINI_API_KEY   required, never put it in the repository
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

from rag_engine import DEFAULT_CHAT_MODEL, RaSaRAG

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
TOP_K = 8
MAX_Q = 1200        # characters in one question
MAX_TURNS = 6       # earlier messages sent back for follow-ups
MAX_TURN_CHARS = 2500

STARTERS = [
    {"text": "How does Dr. Sathyanarayana explain the 22 śrutis?", "lang": "en"},
    {"text": "What does Caturdaṇḍīprakāśikā say about the vīṇā frets?", "lang": "en"},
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
                _rag = RaSaRAG(chat_model=CHAT_MODEL)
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


# ---------- routes ----------
@app.get("/health")
def health():
    try:
        r = rag()
        return {"ok": True, "chunks": len(r.chunks), "dense": bool(r.has_dense_index and _dense_ok)}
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
        try:
            gen, passages = r.answer_stream(
                question=q,
                history=history or None,
                top_k=TOP_K,
                mode=mode,
                languages=body.languages or None,
                categories=body.categories or None,
            )
            yield _line({
                "type": "sources",
                "sources": [
                    {
                        "n": i,
                        "title": p.title,
                        "category": p.category,
                        "language": p.language,
                        "voice": p.voice,
                        "text": p.text[:900],
                    }
                    for i, p in enumerate(passages, start=1)
                ],
            })
            for piece in gen:
                yield _line({"type": "delta", "text": piece})
            yield _line({"type": "done"})
        except Exception as exc:
            msg = str(exc)
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                msg = "RaSa is resting: the free answer quota is used up for now. Please try again later."
            elif "503" in msg or "UNAVAILABLE" in msg:
                msg = "The answering service is busy. Please try again in a minute."
            else:
                print(f"[error] chat: {exc}")
                msg = "Something went wrong while answering. Please try again."
            yield _line({"type": "error", "message": msg})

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
