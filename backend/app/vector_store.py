"""Qdrant vector store wrapper with embedded local mode and remote server support."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointIdsList,
    PointStruct,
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


def ensure_collection(collection_name: str, dim: int = EMBEDDING_DIM) -> None:
    client = get_qdrant()
    existing = {c.name for c in client.get_collections().collections}
    if collection_name not in existing:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )


def delete_collection(collection_name: str) -> None:
    client = get_qdrant()
    existing = {c.name for c in client.get_collections().collections}
    if collection_name in existing:
        client.delete_collection(collection_name=collection_name)


def upsert_chunk_vectors(
    collection_name: str,
    chunks: list[dict[str, Any]],
    vectors: list[list[float]],
) -> None:
    if not chunks:
        return
    ensure_collection(collection_name, dim=len(vectors[0]))
    points = [
        PointStruct(
            id=ch["id"],
            vector=vec,
            payload={
                "source_id": ch["source_id"],
                "space_id": ch["space_id"],
                "chunk_index": ch["chunk_index"],
                "heading": ch.get("heading"),
                "content": ch["content"],
                "token_estimate": ch["token_estimate"],
                **ch.get("metadata", {}),
            },
        )
        for ch, vec in zip(chunks, vectors)
    ]
    get_qdrant().upsert(collection_name=collection_name, points=points)


def delete_chunk_vectors(collection_name: str, chunk_ids: list[str]) -> None:
    if not chunk_ids:
        return
    client = get_qdrant()
    existing = {c.name for c in client.get_collections().collections}
    if collection_name not in existing:
        return
    client.delete(
        collection_name=collection_name,
        points_selector=PointIdsList(points=chunk_ids),
    )


def search_vectors(
    collection_name: str,
    query_vector: list[float],
    limit: int = 10,
    tag: str | None = None,
    source_type: str | None = None,
) -> list[dict[str, Any]]:
    client = get_qdrant()
    existing = {c.name for c in client.get_collections().collections}
    if collection_name not in existing:
        return []

    conditions = []
    if tag:
        conditions.append(FieldCondition(key="tag", match=MatchValue(value=tag)))
    if source_type:
        conditions.append(FieldCondition(key="source_type", match=MatchValue(value=source_type)))
    query_filter = Filter(must=conditions) if conditions else None

    resp = client.query_points(
        collection_name=collection_name,
        query=query_vector,
        query_filter=query_filter,
        limit=limit,
        with_payload=True,
    )
    results = []
    for hit in resp.points:
        payload = hit.payload or {}
        results.append(
            {
                "chunk_id": str(hit.id),
                "score": float(hit.score),
                "source_id": payload.get("source_id", ""),
                "filename": payload.get("filename", ""),
                "source_type": payload.get("source_type", "TXT"),
                "tag": payload.get("tag", "general"),
                "chunk_index": payload.get("chunk_index", 0),
                "heading": payload.get("heading"),
                "content": payload.get("content", ""),
                "token_estimate": payload.get("token_estimate", 0),
            }
        )
    return results
