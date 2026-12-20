"""Hybrid retrieval combining Qdrant dense vectors with BM25 via RRF."""

from __future__ import annotations

import re
import time
from typing import Any, Literal

from rank_bm25 import BM25Okapi

from app import db, embeddings, vector_store

RetrievalMode = Literal["hybrid", "semantic", "bm25"]
TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text)]


def _bm25_search(
    space_id: str,
    query: str,
    limit: int,
    tag: str | None = None,
    source_type: str | None = None,
) -> list[dict[str, Any]]:
    chunks = db.get_all_chunks_for_space(space_id)
    if tag:
        chunks = [c for c in chunks if c["metadata"].get("tag") == tag]
    if source_type:
        chunks = [c for c in chunks if c["metadata"].get("source_type") == source_type]
    if not chunks:
        return []

    tokenized_corpus = [_tokenize(c["content"]) for c in chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    scores = bm25.get_scores(_tokenize(query))

    ranked = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)
    max_score = max((float(s) for _, s in ranked), default=0.0) or 1.0

    results = []
    for ch, raw_score in ranked[:limit]:
        if raw_score <= 0 and len(results) >= 1:
            continue
        meta = ch["metadata"]
        results.append(
            {
                "chunk_id": ch["id"],
                "score": float(raw_score) / max_score if max_score > 0 else 0.0,
                "source_id": ch["source_id"],
                "filename": meta.get("filename", ""),
                "source_type": meta.get("source_type", "TXT"),
                "tag": meta.get("tag", "general"),
                "chunk_index": ch["chunk_index"],
                "heading": ch.get("heading"),
                "content": ch["content"],
                "token_estimate": ch["token_estimate"],
            }
        )
    return results


def _rrf_fuse(
    dense_hits: list[dict[str, Any]],
    sparse_hits: list[dict[str, Any]],
    k: int = 60,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    scores: dict[str, float] = {}
    items: dict[str, dict[str, Any]] = {}

    for rank, hit in enumerate(dense_hits, start=1):
        cid = hit["chunk_id"]
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
        items[cid] = {**hit, "match_type": "semantic"}

    for rank, hit in enumerate(sparse_hits, start=1):
        cid = hit["chunk_id"]
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
        if cid in items:
            items[cid]["match_type"] = "hybrid"
        else:
            items[cid] = {**hit, "match_type": "bm25"}

    max_rrf = max(scores.values(), default=1.0) or 1.0
    ordered = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

    fused = []
    for cid, rrf_score in ordered:
        entry = items[cid]
        entry["score"] = round(rrf_score / max_rrf, 4)
        fused.append(entry)
    return fused


def retrieve(
    space_id: str,
    query: str,
    mode: RetrievalMode = "hybrid",
    top_k: int = 5,
    tag: str | None = None,
    source_type: str | None = None,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    space = db.get_space(space_id)
    if not space:
        raise ValueError(f"Space '{space_id}' not found")

    t0 = time.perf_counter()
    fetch_k = max(top_k * 3, 15)

    if mode == "bm25":
        hits = _bm25_search(space_id, query, top_k, tag=tag, source_type=source_type)
        for h in hits:
            h["score"] = round(h["score"], 4)
            h["match_type"] = "bm25"
    elif mode == "semantic":
        qvec = embeddings.embed_query(query)
        hits = vector_store.search_vectors(
            space["collection_name"], qvec, limit=top_k, tag=tag, source_type=source_type
        )
        for h in hits:
            h["score"] = round(max(0.0, h["score"]), 4)
            h["match_type"] = "semantic"
    else:
        qvec = embeddings.embed_query(query)
        dense_hits = vector_store.search_vectors(
            space["collection_name"], qvec, limit=fetch_k, tag=tag, source_type=source_type
        )
        sparse_hits = _bm25_search(space_id, query, fetch_k, tag=tag, source_type=source_type)
        hits = _rrf_fuse(dense_hits, sparse_hits, top_k=top_k)

    # Apply optional token budget for agent/MCP responses
    if max_tokens is not None and max_tokens > 0:
        budgeted = []
        used = 0
        for h in hits:
            tok = h.get("token_estimate", 0)
            if budgeted and used + tok > max_tokens:
                break
            budgeted.append(h)
            used += tok
        hits = budgeted

    latency_ms = int((time.perf_counter() - t0) * 1000)
    return {
        "space_id": space_id,
        "query": query,
        "mode": mode,
        "latency_ms": latency_ms,
        "results": hits,
    }
