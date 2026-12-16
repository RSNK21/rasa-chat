# Hugging Face Space (Docker) for the RaSa chatbot API.
# Space settings -> Variables and secrets -> add secret GEMINI_API_KEY.
FROM python:3.11-slim

RUN useradd -m -u 1000 user
ENV HOME=/home/user HF_HOME=/home/user/.cache/huggingface PYTHONUNBUFFERED=1
WORKDIR /home/user/app

COPY --chown=user requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

USER user
# Bake the query-embedding model into the image so cold starts are quick.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('intfloat/multilingual-e5-small')"

COPY --chown=user rag_engine.py api.py chunks.json.gz index.npz ./

EXPOSE 7860
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
