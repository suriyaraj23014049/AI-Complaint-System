# AI Complaint System - production image
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.model_cache \
    PORT=7860 \
    DATA_DIR=/data

WORKDIR /app

# CPU-only PyTorch keeps the image ~1.5 GB smaller than the default CUDA build
RUN pip install --no-cache-dir torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download the sentence-embedding model at build time (not on every start)
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

COPY . .

# Non-root user; /data holds the database, training data, models and uploads
RUN useradd -m -u 1000 appuser && mkdir -p /data && chown -R appuser /app /data
USER appuser

EXPOSE 7860

# 1 worker: the ML models live in memory and SQLite prefers a single writer process
CMD gunicorn wsgi:app --bind 0.0.0.0:${PORT} --workers 1 --threads 4 --timeout 300
