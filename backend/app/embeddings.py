"""Pluggable embedding providers with a zero-dependency local default."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

import httpx

from app.config import (
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
    EMBEDDING_PROVIDER,
    OLLAMA_URL,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
)

TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


def _local_hash_embed(text: str, dim: int = EMBEDDING_DIM) -> list[float]:
    """Deterministic feature-hashing dense embedding using word & char 3-grams.

    Requires no API key or model download, making local testing instant.
    Swap EMBEDDING_PROVIDER=ollama or openai for neural embeddings.
    """
    vec = [0.0] * dim
    tokens = [t.lower() for t in TOKEN_RE.findall(text)]
    if not tokens:
        return vec

    features: list[str] = list(tokens)
    # Add light character 3-gram features for partial-word/stem matching
    for tok in tokens:
        if len(tok) >= 4:
            for i in range(len(tok) - 2):
                features.append(f"c:{tok[i:i+3]}")

    counts = Counter(features)
    for feat, count in counts.items():
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(digest, "little")
        bucket = h % dim
        sign = 1.0 if ((h >> 32) & 1) == 0 else -1.0
        weight = 1.0 + math.log(count)
        if feat.startswith("c:"):
            weight *= 0.35
        vec[bucket] += sign * weight

    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []

    if EMBEDDING_PROVIDER == "ollama":
        vectors: list[list[float]] = []
        with httpx.Client(timeout=60.0) as client:
            for text in texts:
                resp = client.post(
                    f"{OLLAMA_URL}/api/embeddings",
                    json={"model": EMBEDDING_MODEL, "prompt": text},
                )
                resp.raise_for_status()
                vectors.append(resp.json()["embedding"])
        return vectors

    if EMBEDDING_PROVIDER == "openai":
        if not OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY must be set when EMBEDDING_PROVIDER=openai")
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(
                f"{OPENAI_BASE_URL}/embeddings",
                headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
                json={"model": EMBEDDING_MODEL, "input": texts},
            )
            resp.raise_for_status()
            data = resp.json()["data"]
            data.sort(key=lambda x: x["index"])
            return [item["embedding"] for item in data]

    return [_local_hash_embed(t, EMBEDDING_DIM) for t in texts]


def embed_query(text: str) -> list[float]:
    return embed_texts([text])[0]


def active_model_label() -> str:
    return f"{EMBEDDING_MODEL} · {EMBEDDING_DIM}d"
