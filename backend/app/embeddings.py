"""Pluggable dense embeddings, sparse BM25 vectors, and cross-encoder reranking."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import Any

import httpx

from app.config import (
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
    EMBEDDING_PROVIDER,
    FASTEMBED_CACHE_PATH,
    OLLAMA_URL,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    RERANK_MODEL,
    RERANK_PROVIDER,
    SPARSE_MODEL,
)

TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")

_dense_model: Any = None
_sparse_model: Any = None
_rerank_model: Any = None


def _get_fastembed_dense() -> Any:
    global _dense_model
    if _dense_model is None:
        from fastembed import TextEmbedding

        _dense_model = TextEmbedding(
            model_name=EMBEDDING_MODEL,
            cache_dir=FASTEMBED_CACHE_PATH,
        )
    return _dense_model


def _get_fastembed_sparse() -> Any:
    global _sparse_model
    if _sparse_model is None:
        from fastembed import SparseTextEmbedding

        _sparse_model = SparseTextEmbedding(
            model_name=SPARSE_MODEL,
            cache_dir=FASTEMBED_CACHE_PATH,
        )
    return _sparse_model


def _get_fastembed_reranker() -> Any:
    global _rerank_model
    if _rerank_model is None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        _rerank_model = TextCrossEncoder(
            model_name=RERANK_MODEL,
            cache_dir=FASTEMBED_CACHE_PATH,
        )
    return _rerank_model


def _local_hash_embed(text: str, dim: int = EMBEDDING_DIM) -> list[float]:
    """Deterministic feature-hashing fallback requiring zero downloads or API keys."""
    vec = [0.0] * dim
    tokens = [t.lower() for t in TOKEN_RE.findall(text)]
    if not tokens:
        return vec

    features: list[str] = list(tokens)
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


def _local_sparse_embed(text: str) -> tuple[list[int], list[float]]:
    """Deterministic hashed sparse term-frequency vector for offline BM25-style indexing."""
    tokens = [t.lower() for t in TOKEN_RE.findall(text)]
    if not tokens:
        return [], []
    counts = Counter(tokens)
    bucket_weights: dict[int, float] = {}
    for tok, cnt in counts.items():
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest()
        idx = int.from_bytes(digest, "little") % 2_000_000
        # Sublinear BM25-like term saturation
        tf = (cnt * 2.2) / (cnt + 1.2)
        bucket_weights[idx] = bucket_weights.get(idx, 0.0) + tf
    ordered = sorted(bucket_weights.items())
    return [k for k, _ in ordered], [round(v, 5) for _, v in ordered]


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []

    if EMBEDDING_PROVIDER == "fastembed":
        model = _get_fastembed_dense()
        return [vec.tolist() for vec in model.embed(texts)]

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
    if EMBEDDING_PROVIDER == "fastembed":
        model = _get_fastembed_dense()
        return next(iter(model.query_embed(text))).tolist()
    return embed_texts([text])[0]


def sparse_embed_texts(texts: list[str]) -> list[tuple[list[int], list[float]]]:
    if not texts:
        return []
    if EMBEDDING_PROVIDER == "local-hash":
        return [_local_sparse_embed(t) for t in texts]
    model = _get_fastembed_sparse()
    return [(sp.indices.tolist(), sp.values.tolist()) for sp in model.embed(texts)]


def sparse_embed_query(text: str) -> tuple[list[int], list[float]]:
    if EMBEDDING_PROVIDER == "local-hash":
        return _local_sparse_embed(text)
    model = _get_fastembed_sparse()
    sp = next(iter(model.query_embed(text)))
    return sp.indices.tolist(), sp.values.tolist()


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def rerank_hits(query: str, hits: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
    """Rerank candidate chunks using an ONNX Cross-Encoder (or lexical fallback)."""
    if not hits:
        return []

    use_lexical = RERANK_PROVIDER == "lexical" or EMBEDDING_PROVIDER == "local-hash"
    if not use_lexical:
        reranker = _get_fastembed_reranker()
        raw_scores = list(reranker.rerank(query, [h["content"] for h in hits]))
        scored = []
        for hit, logit in zip(hits, raw_scores):
            scored.append(
                {
                    **hit,
                    "rerank_logit": float(logit),
                    "score": round(_sigmoid(float(logit)), 4),
                    "reranked": True,
                }
            )
        scored.sort(key=lambda x: x["rerank_logit"], reverse=True)
        for item in scored:
            item.pop("rerank_logit", None)
        return scored[:top_k]

    # Fast lexical overlap + exact-phrase boost fallback
    q_tokens = [t.lower() for t in TOKEN_RE.findall(query)]
    q_set = set(q_tokens) or {""}
    q_lower = query.strip().lower()
    scored = []
    for hit in hits:
        c_lower = hit["content"].lower()
        c_tokens = set(TOKEN_RE.findall(c_lower))
        overlap = len(q_set & c_tokens) / len(q_set)
        phrase_bonus = 0.15 if q_lower and q_lower in c_lower else 0.0
        blended = min(1.0, 0.55 * float(hit.get("score", 0.0)) + 0.45 * overlap + phrase_bonus)
        scored.append({**hit, "score": round(blended, 4), "reranked": True})
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]


def active_model_label() -> str:
    return f"{EMBEDDING_MODEL} · {EMBEDDING_DIM}d"


def active_reranker_label() -> str:
    if RERANK_PROVIDER == "lexical" or EMBEDDING_PROVIDER == "local-hash":
        return "lexical-overlap"
    return RERANK_MODEL
