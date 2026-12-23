"""Qdrant vector store supporting native dense + sparse BM25 RRF, multi-tags, and atomic memories."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    Fusion,
    FusionQuery,
    MatchAny,
    MatchValue,
    Modifier,
    PointIdsList,
    PointStruct,
    Prefetch,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from app.config import EMBEDDING_DIM, QDRANT_API_KEY, QDRANT_PATH, QDRANT_URL

_client: QdrantClient | None = None


def get_qdrant() -> QdrantClient:
    global _client
    if _client is not None:
        return _client

    if QDRANT_URL:
        _client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
    else:
        Path(QDRANT_PATH).mkdir(parents=True, exist_ok=True)
        _client = QdrantClient(path=QDRANT_PATH)
    return _client


def close_qdrant() -> None:
    global _client
    if _client is not None:
        _client.close()
        _client = None


def qdrant_mode_label() -> str:
    return f"Qdrant ({QDRANT_URL})" if QDRANT_URL else "Qdrant (local embedded)"


def memory_collection_name(space_id: str) -> str:
    return f"mem_{space_id.replace('-', '_')}"


def _collection_exists(collection_name: str) -> bool:
    client = get_qdrant()
    return any(c.name == collection_name for c in client.get_collections().collections)


def is_hybrid_collection(collection_name: str) -> bool:
    """Return True if the collection uses named 'dense' + sparse 'bm25' vectors."""
    if not _collection_exists(collection_name):
        return False
    info = get_qdrant().get_collection(collection_name)
    vectors_cfg = info.config.params.vectors
    return isinstance(vectors_cfg, dict) and "dense" in vectors_cfg


def ensure_collection(collection_name: str, dim: int = EMBEDDING_DIM) -> None:
    if _collection_exists(collection_name):
        return
    get_qdrant().create_collection(
        collection_name=collection_name,
        vectors_config={"dense": VectorParams(size=dim, distance=Distance.COSINE)},
        sparse_vectors_config={"bm25": SparseVectorParams(modifier=Modifier.IDF)},
    )


def delete_collection(collection_name: str) -> None:
    if _collection_exists(collection_name):
        get_qdrant().delete_collection(collection_name=collection_name)


def upsert_chunk_vectors(
    collection_name: str,
    chunks: list[dict[str, Any]],
    dense_vectors: list[list[float]],
    sparse_vectors: list[tuple[list[int], list[float]]] | None = None,
) -> None:
    if not chunks:
        return
    ensure_collection(collection_name, dim=len(dense_vectors[0]))
    hybrid = is_hybrid_collection(collection_name)

    points: list[PointStruct] = []
    for idx, (ch, dvec) in enumerate(zip(chunks, dense_vectors)):
        payload = {
            "source_id": ch["source_id"],
            "space_id": ch["space_id"],
            "chunk_index": ch["chunk_index"],
            "heading": ch.get("heading"),
            "content": ch["content"],
            "token_estimate": ch["token_estimate"],
            **ch.get("metadata", {}),
        }
        if hybrid:
            vec_data: dict[str, Any] = {"dense": dvec}
            if sparse_vectors and idx < len(sparse_vectors):
                sp_idx, sp_val = sparse_vectors[idx]
                if sp_idx:
                    vec_data["bm25"] = SparseVector(indices=sp_idx, values=sp_val)
            points.append(PointStruct(id=ch["id"], vector=vec_data, payload=payload))
        else:
            points.append(PointStruct(id=ch["id"], vector=dvec, payload=payload))

    get_qdrant().upsert(collection_name=collection_name, points=points)


def upsert_memory_point(
    space_id: str,
    memory: dict[str, Any],
    dense_vector: list[float],
    sparse_vector: tuple[list[int], list[float]] | None = None,
) -> None:
    col = memory_collection_name(space_id)
    ensure_collection(col, dim=len(dense_vector))
    vec_data: dict[str, Any] = {"dense": dense_vector}
    if sparse_vector and sparse_vector[0]:
        vec_data["bm25"] = SparseVector(indices=sparse_vector[0], values=sparse_vector[1])

    payload = {
        "memory_id": memory["id"],
        "space_id": memory["space_id"],
        "fact": memory["fact"],
        "memory_type": memory["memory_type"],
        "tags": memory["tags"],
        "importance": memory["importance"],
        "source_link": memory.get("source_link"),
        "superseded_by": memory.get("superseded_by"),
        "supersedes_id": memory.get("supersedes_id"),
        "archived": bool(memory.get("archived", False)),
        "expires_at": memory.get("expires_at"),
        "created_at": memory["created_at"],
        "updated_at": memory["updated_at"],
    }
    get_qdrant().upsert(
        collection_name=col,
        points=[PointStruct(id=memory["id"], vector=vec_data, payload=payload)],
    )


def delete_chunk_vectors(collection_name: str, chunk_ids: list[str]) -> None:
    if not chunk_ids or not _collection_exists(collection_name):
        return
    get_qdrant().delete(
        collection_name=collection_name,
        points_selector=PointIdsList(points=chunk_ids),
    )


def _build_filter(
    tag: str | None = None,
    tags: list[str] | None = None,
    source_type: str | None = None,
) -> Filter | None:
    must: list[Any] = []
    should: list[Any] = []

    norm_tags: list[str] = []
    if tag:
        norm_tags.append(tag.strip().lower().lstrip("#"))
    if tags:
        for t in tags:
            cleaned = t.strip().lower().lstrip("#")
            if cleaned and cleaned not in norm_tags:
                norm_tags.append(cleaned)

    if norm_tags:
        # Match either new multi-tag 'tags' array or legacy single 'tag' field
        should.append(FieldCondition(key="tags", match=MatchAny(any=norm_tags)))
        should.append(FieldCondition(key="tag", match=MatchAny(any=norm_tags)))

    if source_type:
        must.append(FieldCondition(key="source_type", match=MatchValue(value=source_type)))

    if not must and not should:
        return None
    if should and must:
        return Filter(must=[*must, Filter(should=should)])
    if should:
        return Filter(should=should)
    return Filter(must=must)


def _format_points(points: list[Any], match_type: str) -> list[dict[str, Any]]:
    results = []
    for hit in points:
        payload = hit.payload or {}
        tags = payload.get("tags") or ([payload["tag"]] if payload.get("tag") else ["general"])
        results.append(
            {
                "chunk_id": str(hit.id),
                "score": float(hit.score),
                "space_id": payload.get("space_id", ""),
                "source_id": payload.get("source_id", ""),
                "filename": payload.get("filename", ""),
                "source_type": payload.get("source_type", "TXT"),
                "tag": tags[0] if tags else "general",
                "tags": tags,
                "chunk_index": payload.get("chunk_index", 0),
                "heading": payload.get("heading"),
                "content": payload.get("content", ""),
                "token_estimate": payload.get("token_estimate", 0),
                "created_at": payload.get("created_at"),
                "updated_at": payload.get("updated_at"),
                "expires_at": payload.get("expires_at"),
                "source_link": payload.get("source_link"),
                "metadata": payload.get("custom_metadata") or {},
                "match_type": match_type,
            }
        )
    return results


def search_vectors(
    collection_name: str,
    query_vector: list[float],
    limit: int = 10,
    tag: str | None = None,
    tags: list[str] | None = None,
    source_type: str | None = None,
) -> list[dict[str, Any]]:
    if not _collection_exists(collection_name):
        return []
    qfilter = _build_filter(tag=tag, tags=tags, source_type=source_type)
    hybrid = is_hybrid_collection(collection_name)

    resp = get_qdrant().query_points(
        collection_name=collection_name,
        query=query_vector,
        using="dense" if hybrid else None,
        query_filter=qfilter,
        limit=limit,
        with_payload=True,
    )
    return _format_points(resp.points, "semantic")


def search_sparse(
    collection_name: str,
    sparse_query: tuple[list[int], list[float]],
    limit: int = 10,
    tag: str | None = None,
    tags: list[str] | None = None,
    source_type: str | None = None,
) -> list[dict[str, Any]]:
    indices, values = sparse_query
    if not indices or not is_hybrid_collection(collection_name):
        return []
    qfilter = _build_filter(tag=tag, tags=tags, source_type=source_type)
    resp = get_qdrant().query_points(
        collection_name=collection_name,
        query=SparseVector(indices=indices, values=values),
        using="bm25",
        query_filter=qfilter,
        limit=limit,
        with_payload=True,
    )
    hits = _format_points(resp.points, "bm25")
    max_s = max((h["score"] for h in hits), default=1.0) or 1.0
    for h in hits:
        h["score"] = h["score"] / max_s if max_s > 0 else 0.0
    return hits


def search_hybrid_native(
    collection_name: str,
    query_vector: list[float],
    sparse_query: tuple[list[int], list[float]],
    limit: int = 10,
    prefetch_limit: int = 25,
    tag: str | None = None,
    tags: list[str] | None = None,
    source_type: str | None = None,
) -> list[dict[str, Any]]:
    if not is_hybrid_collection(collection_name):
        return []
    qfilter = _build_filter(tag=tag, tags=tags, source_type=source_type)
    indices, values = sparse_query
    prefetches = [
        Prefetch(query=query_vector, using="dense", filter=qfilter, limit=prefetch_limit)
    ]
    if indices:
        prefetches.append(
            Prefetch(
                query=SparseVector(indices=indices, values=values),
                using="bm25",
                filter=qfilter,
                limit=prefetch_limit,
            )
        )
    resp = get_qdrant().query_points(
        collection_name=collection_name,
        prefetch=prefetches,
        query=FusionQuery(fusion=Fusion.RRF),
        limit=limit,
        with_payload=True,
    )
    hits = _format_points(resp.points, "hybrid")
    max_s = max((h["score"] for h in hits), default=1.0) or 1.0
    for h in hits:
        h["score"] = h["score"] / max_s if max_s > 0 else 0.0
    return hits


def search_memory_dense(
    space_id: str,
    query_vector: list[float],
    limit: int = 10,
) -> list[tuple[str, float]]:
    """Return [(memory_id, cosine_similarity)] from the space's memory collection."""
    col = memory_collection_name(space_id)
    if not _collection_exists(col):
        return []
    resp = get_qdrant().query_points(
        collection_name=col,
        query=query_vector,
        using="dense" if is_hybrid_collection(col) else None,
        limit=limit,
        with_payload=False,
    )
    return [(str(pt.id), float(pt.score)) for pt in resp.points]


def search_memory_hybrid(
    space_id: str,
    query_vector: list[float],
    sparse_query: tuple[list[int], list[float]],
    limit: int = 25,
) -> list[tuple[str, float]]:
    """Return [(memory_id, normalized_relevance)] using hybrid RRF on mem_<space>."""
    col = memory_collection_name(space_id)
    if not _collection_exists(col):
        return []
    if not is_hybrid_collection(col):
        return search_memory_dense(space_id, query_vector, limit=limit)

    indices, values = sparse_query
    prefetches = [Prefetch(query=query_vector, using="dense", limit=max(limit * 2, 25))]
    if indices:
        prefetches.append(
            Prefetch(
                query=SparseVector(indices=indices, values=values),
                using="bm25",
                limit=max(limit * 2, 25),
            )
        )
    resp = get_qdrant().query_points(
        collection_name=col,
        prefetch=prefetches,
        query=FusionQuery(fusion=Fusion.RRF),
        limit=limit,
        with_payload=False,
    )
    pts = [(str(pt.id), float(pt.score)) for pt in resp.points]
    max_s = max((s for _, s in pts), default=1.0) or 1.0
    return [(mid, s / max_s) for mid, s in pts]
