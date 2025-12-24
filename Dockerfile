# syntax=docker/dockerfile:1
FROM python:3.10-slim

# Install system deps (build tools for some libs)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    POETRY_VIRTUALENVS_CREATE=false

WORKDIR /app

# Install Python deps first (leverage layer cache)
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY app ./app
COPY README.md ./README.md

# Create directories for RAG persistence
RUN mkdir -p /app/app/documents /app/app/chroma_collections

EXPOSE 8000

# Health env defaults (can be overridden at runtime)
ENV OPENAI_CHAT_MODEL=gpt-4o \
    OPENAI_EMBED_MODEL=text-embedding-3-large

# Start server
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
