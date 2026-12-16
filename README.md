# Dr. R. Sathyanarayana Corpus — Gemini RAG

A complete, ready-to-deploy Retrieval-Augmented Generation (RAG) system over the collected works of Padma Shri Mahamahopādhyāya Dr. R. Sathyanarayana (183 works, ~1.95M words across English, Kannada, and Sanskrit/Hindi), using **Google Gemini** (`gemini-embedding-001` + `gemini-3.5-flash-lite`) as the answering agent.

## What's Included

- **`chunks.json.gz`** — Pre-chunked corpus (11,525 chunks of ~200 words with 30-word overlap), already extracted from `All works of RaSa.rar` and enriched with `title`, `category`, `language`, and `voice` metadata from `Catalogue of works.csv`.
- **`build_index_colab.ipynb`** — Google Colab notebook to embed `chunks.json.gz` (or re-unpack `All works of RaSa.rar`) into `index.npz` using `gemini-embedding-001`, with resumable caching and an interactive Gemini RAG test cell.
- **`rag_engine.py`** — Core Python RAG engine featuring Hybrid Retrieval (dense cosine similarity + pure-Python BM25 with IAST diacritic folding fused via Reciprocal Rank Fusion), metadata filters, follow-up query rewriting, and streaming Gemini answers with inline `[1]` citations.
- **`app.py`** — Streamlit chat interface ready for local use or deployment on [Streamlit Community Cloud](https://share.streamlit.io).
- **`requirements.txt`** — Minimal Python dependencies.

## Quick Start

### 1. Build the semantic embedding index (`index.npz`) in Google Colab
1. Open `build_index_colab.ipynb` in [Google Colab](https://colab.research.google.com).
2. In Colab Secrets (key icon on the left), add `GEMINI_KEY` with your Gemini API key and enable notebook access.
3. Upload `chunks.json.gz` (fast — no RAR unpacking needed!) or `All works of RaSa.rar` to `/content/` (or Google Drive).
4. Run all cells. Cell 3 is resumable if you hit free-tier quota. Download the generated `index.npz`.

> **Tip:** You can test `app.py` or `rag_engine.py` *immediately* before building `index.npz` — it automatically falls back to keyword (BM25) retrieval + Gemini answering until `index.npz` is placed in the same folder.

### 2. Run Locally
```bash
pip install -r requirements.txt
export GEMINI_API_KEY="your-api-key"
streamlit run app.py
```

Or query from the command line:
```bash
GEMINI_API_KEY="your-api-key" python rag_engine.py "How does Dr. Sathyanarayana explain the 22 shrutis?"
```

### 3. Deploy to Streamlit Community Cloud
1. Push `app.py`, `rag_engine.py`, `requirements.txt`, `chunks.json.gz`, and `index.npz` to a (private or public) GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io), connect your repository, and set `app.py` as the main file.
3. Under **App Settings → Secrets**, add:
   ```toml
   GEMINI_API_KEY = "your-api-key"
   ```

## 4. Web API for brahmavidya.co.in (`api.py`)

The chat on brahmavidya.co.in (the floating lotus) talks to `api.py`, a small FastAPI server
that wraps `rag_engine.py`. It limits how fast one visitor can ask and saves the
"say something about the answer" notes.

**How it answers: passages first, AI second.**
- Every question is answered first by the free search (local E5 embeddings + BM25; no key,
  no cost). The visitor sees the best passages from Dr. Sathyanarayana's own writing, with the
  sentences that answer the question picked out and the matched words marked.
- If `GEMINI_API_KEY` is set, Gemini then writes a short summary above those passages, with
  [1] [2] references to them.
- If there is no key, or the quota runs out, or Gemini is down, the passages still stand on
  their own. After a quota error the server stops asking Gemini for 15 minutes
  (`AI_PAUSE_SECONDS`), so visitors never wait on a dead service.
- `AI_ANSWERS=off` keeps it passages-only even with a key. `/health` shows `"ai": "on" | "paused" | "off"`.

**Run it locally**
```bash
pip install -r requirements-api.txt
export GEMINI_API_KEY="your-api-key"   # optional: leave out for passages-only answers
uvicorn api:app --port 7860
```

**Host it free on Hugging Face Spaces**
1. huggingface.co → New Space → SDK **Docker** → name it `rasa-chat` (CPU basic, free).
2. Upload `Dockerfile`, `requirements-api.txt`, `rag_engine.py`, `api.py`, `chunks.json.gz`,
   `index.npz`, and `SPACE_README.md` renamed to `README.md`.
3. Optional: Settings → Variables and secrets → **New secret** `GEMINI_API_KEY` for the AI
   summaries (without it the bot answers with passages only). Also optional: `ADMIN_TOKEN`
   (to download feedback at `/feedback?token=...`), `RATE_PER_MIN`, `RATE_PER_DAY`.
4. When the Space shows *Running*, open `https://<user>-rasa-chat.hf.space/health`.
5. Put that address in the website's `site.json` → `rasa_chat.endpoint` and push.

Notes: a free Space sleeps after about two days without visitors and wakes on the next
question (first answer then takes about a minute). Feedback is kept in `feedback.jsonl`,
which a free Space loses on restart; download it now and then, or attach Space storage and
set `FEEDBACK_FILE=/data/feedback.jsonl`. Only brahmavidya.co.in (and localhost) may call
the API; change `ALLOWED_ORIGINS` to add another site.
