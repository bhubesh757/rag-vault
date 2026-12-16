# syntax=docker/dockerfile:1
# RAG API image: ragkit + FastAPI served by uvicorn. Build from the repository root:
#   docker build -f skills/rag-production-engineering/templates/Dockerfile -t rag-api:dev .
FROM python:3.12-slim AS build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /build
COPY requirements.txt ./
RUN python -m venv /venv && /venv/bin/pip install -r requirements.txt \
    && /venv/bin/pip install "fastapi>=0.110" "uvicorn[standard]>=0.29" "httpx>=0.27" \
       "qdrant-client>=1.9" "redis>=5" "numpy>=1.26"

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PATH="/venv/bin:$PATH" \
    PYTHONPATH=/app/shared RAGKIT_LOG_LEVEL=INFO PORT=8000
RUN useradd --create-home --uid 10001 rag
COPY --from=build /venv /venv
WORKDIR /app
COPY shared/ragkit /app/shared/ragkit
COPY skills/rag-production-engineering/scripts /app/scripts
COPY skills/rag-production-engineering/data/config.json /app/config.json
USER rag
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8000\")}/health', timeout=2)"
# Secrets (OPENAI_API_KEY, RAG_API_KEYS, ...) are injected at runtime, never baked into the image.
CMD ["sh", "-c", "python /app/scripts/rag_api.py serve --host 0.0.0.0 --port ${PORT} --config /app/config.json"]
