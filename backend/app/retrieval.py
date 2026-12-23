"""Hybrid retrieval with multi-space search (#11), multi-tags (#4), date/expiry filters (#5, #13), reranking, and context expansion."""

from __future__ import annotations

import re
import time
from datetime import datetime, timezone
from typing import Any, Literal

from rank_bm25 import BM25Okapi

from app import db, embeddings, vector_store
from app.chunking import estimate_tokens

RetrievalMode = Literal["hybrid", "semantic", "bm25"]
TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text)]


def _normalize_date_bound(bound: str | None, end_of_day: bool = False) -> str | None:
    if not bound or not bound.strip():
        return None
    s = bound.strip()
    if len(s) == 10 and s[4] == "-" and s[7] == "-":
        return f"{s}T23:59:59.999999+00:00" if end_of_day else f"{s}T00:00:00+00:00"
    return s


def _enrich_hit_timestamps_if_missing(space_id: str, hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Backfill created_at/updated_at/tags from SQLite for pre-v0.3 Qdrant points lacking them."""
    source_cache: dict[str, dict[str, Any] | None] = {}
    for h in hits:
        h["space_id"] = h.get("space_id") or space_id
        if not h.get("updated_at") and h.get("source_id"):
            sid = h["source_id"]
            if sid not in source_cache:
                source_cache[sid] = db.get_source(space_id, sid)
            src = source_cache[sid]
            if src:
                h["created_at"] = src["created_at"]
                h["updated_at"] = src["updated_at"]
                h["tags"] = src["tags"]
                h["tag"] = src["tag"]
                h["metadata"] = src["metadata"]
                h["expires_at"] = src["metadata"].get("expires_at")
                h["source_link"] = src["metadata"].get("source_link")
    return hits


def _filter_temporal_and_expiry(
    hits: list[dict[str, Any]],
    since: str | None,
    until: str | None,
    include_expired: bool = False,
) -> list[dict[str, Any]]:
    now_iso = datetime.now(timezone.utc).isoformat()
    since_iso = _normalize_date_bound(since, end_of_day=False)
    until_iso = _normalize_date_bound(until, end_of_day=True)

    filtered: list[dict[str, Any]] = []
    for h in hits:
        exp = h.get("expires_at")
        if not include_expired and exp and exp <= now_iso:
            continue
        ts = h.get("updated_at") or h.get("created_at")
        if since_iso and ts and ts < since_iso:
            continue
        if until_iso and ts and ts > until_iso:
            continue
        filtered.append(h)
    return filtered


def _legacy_bm25_search(
    space_id: str,
    query: str,
    limit: int,
    tag: str | None = None,
    tags: list[str] | None = None,
    source_type: str | None = None,
) -> list[dict[str, Any]]:
    """Fallback BM25 search over SQLite chunks for pre-hybrid legacy collections."""
    chunks = db.get_all_chunks_for_space(space_id)
    wanted_tags: set[str] = set()
    if tag:
        wanted_tags.add(tag.strip().lower().lstrip("#"))
    if tags:
        wanted_tags.update(t.strip().lower().lstrip("#") for t in tags if t.strip())

    if wanted_tags:
        chunks = [
            c
            for c in chunks
            if wanted_tags
            & set(c["metadata"].get("tags") or ([c["metadata"]["tag"]] if c["metadata"].get("tag") else []))
        ]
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
        c_tags = meta.get("tags") or ([meta["tag"]] if meta.get("tag") else ["general"])
        results.append(
            {
                "chunk_id": ch["id"],
                "score": float(raw_score) / max_score if max_score > 0 else 0.0,
                "space_id": space_id,
                "source_id": ch["source_id"],
                "filename": meta.get("filename", ""),
                "source_type": meta.get("source_type", "TXT"),
                "tag": c_tags[0] if c_tags else "general",
                "tags": c_tags,
                "chunk_index": ch["chunk_index"],
                "heading": ch.get("heading"),
                "content": ch["content"],
                "token_estimate": ch["token_estimate"],
                "created_at": meta.get("created_at"),
                "updated_at": meta.get("updated_at"),
                "expires_at": meta.get("expires_at"),
                "source_link": meta.get("source_link"),
                "metadata": meta.get("custom_metadata") or {},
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


def _expand_adjacent_chunks(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Expand each hit with chunk_index - 1 and chunk_index + 1 from the same source."""
    expanded: list[dict[str, Any]] = []
    for hit in hits:
        sp_id = hit.get("space_id", "")
        source_id = hit.get("source_id", "")
        c_idx = int(hit.get("chunk_index", 0))
        neighbors = db.get_neighbor_chunks(sp_id, source_id, c_idx, radius=1)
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


def _retrieve_candidates_for_space(
    space_id: str,
    query: str,
    mode: RetrievalMode,
    candidate_k: int,
    tag: str | None = None,
    tags: list[str] | None = None,
    source_type: str | None = None,
    since: str | None = None,
    until: str | None = None,
    include_expired: bool = False,
) -> list[dict[str, Any]]:
    space = db.get_space(space_id)
    if not space:
        raise ValueError(f"Space '{space_id}' not found")

    collection = space["collection_name"]
    native_hybrid = vector_store.is_hybrid_collection(collection)
    # Over-fetch slightly when temporal filtering is active
    fetch_k = candidate_k * 2 if (since or until) else candidate_k
    prefetch_k = max(fetch_k * 2, 25)

    if mode == "bm25":
        if native_hybrid:
            sp_q = embeddings.sparse_embed_query(query)
            hits = vector_store.search_sparse(
                collection, sp_q, limit=fetch_k, tag=tag, tags=tags, source_type=source_type
            )
            if not hits:
                hits = _legacy_bm25_search(
                    space_id, query, fetch_k, tag=tag, tags=tags, source_type=source_type
                )
        else:
            hits = _legacy_bm25_search(
                space_id, query, fetch_k, tag=tag, tags=tags, source_type=source_type
            )
    elif mode == "semantic":
        qvec = embeddings.embed_query(query)
        hits = vector_store.search_vectors(
            collection, qvec, limit=fetch_k, tag=tag, tags=tags, source_type=source_type
        )
    else:
        qvec = embeddings.embed_query(query)
        if native_hybrid:
            sp_q = embeddings.sparse_embed_query(query)
            hits = vector_store.search_hybrid_native(
                collection,
                qvec,
                sp_q,
                limit=fetch_k,
                prefetch_limit=prefetch_k,
                tag=tag,
                tags=tags,
                source_type=source_type,
            )
        else:
            dense_hits = vector_store.search_vectors(
                collection, qvec, limit=prefetch_k, tag=tag, tags=tags, source_type=source_type
            )
            sparse_hits = _legacy_bm25_search(
                space_id, query, prefetch_k, tag=tag, tags=tags, source_type=source_type
            )
            hits = _rrf_fuse(dense_hits, sparse_hits, top_k=fetch_k)

    hits = _enrich_hit_timestamps_if_missing(space_id, hits)
    hits = _filter_temporal_and_expiry(hits, since=since, until=until, include_expired=include_expired)
    for h in hits:
        h["score"] = round(max(0.0, float(h["score"])), 4)
    return hits[:candidate_k]


def retrieve(
    space_id: str,
    query: str,
    mode: RetrievalMode = "hybrid",
    top_k: int = 5,
    rerank: bool = False,
    expand_context: bool = False,
    tag: str | None = None,
    tags: list[str] | None = None,
    source_type: str | None = None,
    since: str | None = None,
    until: str | None = None,
    include_expired: bool = False,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    return retrieve_multi(
        spaces=[space_id],
        query=query,
        mode=mode,
        top_k=top_k,
        rerank=rerank,
        expand_context=expand_context,
        tag=tag,
        tags=tags,
        source_type=source_type,
        since=since,
        until=until,
        include_expired=include_expired,
        max_tokens=max_tokens,
    )


def retrieve_multi(
    spaces: list[str],
    query: str,
    mode: RetrievalMode = "hybrid",
    top_k: int = 5,
    rerank: bool = False,
    expand_context: bool = False,
    tag: str | None = None,
    tags: list[str] | None = None,
    source_type: str | None = None,
    since: str | None = None,
    until: str | None = None,
    include_expired: bool = False,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    """Retrieve across one or multiple spaces with merged ranking (#11)."""
    if not spaces:
        raise ValueError("At least one space must be specified")

    t0 = time.perf_counter()
    candidate_k = max(top_k * 4, 20) if (rerank or len(spaces) > 1) else top_k

    all_hits: list[dict[str, Any]] = []
    for sp_id in spaces:
        sp_hits = _retrieve_candidates_for_space(
            space_id=sp_id,
            query=query,
            mode=mode,
            candidate_k=candidate_k,
            tag=tag,
            tags=tags,
            source_type=source_type,
            since=since,
            until=until,
            include_expired=include_expired,
        )
        all_hits.extend(sp_hits)

    if rerank and all_hits:
        hits = embeddings.rerank_hits(query, all_hits, top_k=top_k)
    else:
        all_hits.sort(key=lambda h: float(h.get("score", 0.0)), reverse=True)
        hits = all_hits[:top_k]

    if expand_context and hits:
        hits = _expand_adjacent_chunks(hits)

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
        "space_id": spaces[0],
        "spaces": spaces,
        "query": query,
        "mode": mode,
        "reranked": rerank,
        "context_expanded": expand_context,
        "latency_ms": latency_ms,
        "results": hits,
    }
