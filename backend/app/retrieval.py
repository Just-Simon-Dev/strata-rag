"""Hybrid retrieval combining Qdrant dense + sparse BM25 RRF, reranking, and context expansion."""

from __future__ import annotations

import re
import time
from typing import Any, Literal

from rank_bm25 import BM25Okapi

from app import db, embeddings, vector_store
from app.chunking import estimate_tokens

RetrievalMode = Literal["hybrid", "semantic", "bm25"]
TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text)]


def _legacy_bm25_search(
    space_id: str,
    query: str,
    limit: int,
    tag: str | None = None,
    source_type: str | None = None,
) -> list[dict[str, Any]]:
    """Fallback BM25 search over SQLite chunks for pre-hybrid legacy collections."""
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
                "match_type": "bm25",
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


def _expand_adjacent_chunks(space_id: str, hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Expand each hit with chunk_index - 1 and chunk_index + 1 from the same source."""
    expanded: list[dict[str, Any]] = []
    for hit in hits:
        source_id = hit.get("source_id", "")
        c_idx = int(hit.get("chunk_index", 0))
        neighbors = db.get_neighbor_chunks(space_id, source_id, c_idx, radius=1)
        if len(neighbors) <= 1:
            expanded.append({**hit, "context_expanded": False})
            continue

        merged_text = "\n\n".join(n["content"].strip() for n in neighbors if n["content"].strip())
        window = [neighbors[0]["chunk_index"], neighbors[-1]["chunk_index"]]
        expanded.append(
            {
                **hit,
                "content": merged_text,
                "token_estimate": estimate_tokens(merged_text),
                "context_expanded": True,
                "context_window": window,
            }
        )
    return expanded


def retrieve(
    space_id: str,
    query: str,
    mode: RetrievalMode = "hybrid",
    top_k: int = 5,
    rerank: bool = False,
    expand_context: bool = False,
    tag: str | None = None,
    source_type: str | None = None,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    space = db.get_space(space_id)
    if not space:
        raise ValueError(f"Space '{space_id}' not found")

    t0 = time.perf_counter()
    collection = space["collection_name"]
    native_hybrid = vector_store.is_hybrid_collection(collection)
    candidate_k = max(top_k * 4, 20) if rerank else top_k
    prefetch_k = max(candidate_k * 2, 25)

    if mode == "bm25":
        if native_hybrid:
            sp_q = embeddings.sparse_embed_query(query)
            hits = vector_store.search_sparse(
                collection, sp_q, limit=candidate_k, tag=tag, source_type=source_type
            )
            if not hits:
                hits = _legacy_bm25_search(
                    space_id, query, candidate_k, tag=tag, source_type=source_type
                )
        else:
            hits = _legacy_bm25_search(
                space_id, query, candidate_k, tag=tag, source_type=source_type
            )
        for h in hits:
            h["score"] = round(max(0.0, float(h["score"])), 4)
    elif mode == "semantic":
        qvec = embeddings.embed_query(query)
        hits = vector_store.search_vectors(
            collection, qvec, limit=candidate_k, tag=tag, source_type=source_type
        )
        for h in hits:
            h["score"] = round(max(0.0, float(h["score"])), 4)
    else:
        qvec = embeddings.embed_query(query)
        if native_hybrid:
            sp_q = embeddings.sparse_embed_query(query)
            hits = vector_store.search_hybrid_native(
                collection,
                qvec,
                sp_q,
                limit=candidate_k,
                prefetch_limit=prefetch_k,
                tag=tag,
                source_type=source_type,
            )
            for h in hits:
                h["score"] = round(max(0.0, float(h["score"])), 4)
        else:
            dense_hits = vector_store.search_vectors(
                collection, qvec, limit=prefetch_k, tag=tag, source_type=source_type
            )
            sparse_hits = _legacy_bm25_search(
                space_id, query, prefetch_k, tag=tag, source_type=source_type
            )
            hits = _rrf_fuse(dense_hits, sparse_hits, top_k=candidate_k)

    if rerank and hits:
        hits = embeddings.rerank_hits(query, hits, top_k=top_k)
    else:
        hits = hits[:top_k]

    if expand_context and hits:
        hits = _expand_adjacent_chunks(space_id, hits)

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
        "reranked": rerank,
        "context_expanded": expand_context,
        "latency_ms": latency_ms,
        "results": hits,
    }
