"""Runtime configuration for Strata RAG."""

from __future__ import annotations

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("STRATA_DATA_DIR", str(ROOT_DIR / "data")))
SQLITE_PATH = Path(os.getenv("STRATA_DB_PATH", str(DATA_DIR / "strata.db")))

# Qdrant settings: if QDRANT_URL is set, connects to server; otherwise uses local embedded storage.
QDRANT_URL = os.getenv("QDRANT_URL", "").strip() or None
QDRANT_PATH = os.getenv("QDRANT_PATH", str(DATA_DIR / "qdrant"))
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "").strip() or None

# Embedding settings: local-hash | ollama | openai
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "local-hash").strip().lower()
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "local-ngram-384").strip()
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "384"))

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()

DATA_DIR.mkdir(parents=True, exist_ok=True)
