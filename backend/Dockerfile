FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# Install dependencies first for better layer caching
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY app ./app
RUN uv sync --frozen --no-dev

RUN mkdir -p /data/fastembed

ENV STRATA_DATA_DIR=/data \
    STRATA_DB_PATH=/data/strata.db \
    FASTEMBED_CACHE_PATH=/data/fastembed \
    QDRANT_URL=http://qdrant:6333 \
    PYTHONUNBUFFERED=1

EXPOSE 8000

CMD ["uv", "run", "--no-sync", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
