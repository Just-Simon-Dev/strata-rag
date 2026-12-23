"""Document ingestion, deduplication, and space re-indexing."""

from __future__ import annotations

from typing import Any

from app import chunking, db, embeddings, vector_store


def ingest_text(
    space_id: str,
    filename: str,
    text: str,
    tag: str = "general",
    source_type: str | None = None,
) -> dict[str, Any]:
    space = db.get_space(space_id)
    if not space:
        raise ValueError(f"Space '{space_id}' not found")

    resolved_type = source_type or chunking.detect_source_type(filename)
    digest = chunking.sha256_text(text)
    drafts = chunking.chunk_text(
        text,
        chunk_size_tokens=space["chunk_size"],
        overlap_tokens=space["chunk_overlap"],
        source_type=resolved_type,
    )
    chunk_dicts = [
        {
            "index": d.index,
            "content": d.content,
            "token_estimate": d.token_estimate,
            "heading": d.heading,
        }
        for d in drafts
    ]

    source_meta, stored_chunks, skipped = db.upsert_source_and_chunks(
        space_id=space_id,
        filename=filename,
        source_type=resolved_type,
        tag=tag.strip() or "general",
        sha256=digest,
        raw_text=text,
        chunks=chunk_dicts,
    )

    if not skipped and stored_chunks:
        texts = [c["content"] for c in stored_chunks]
        dense_vecs = embeddings.embed_texts(texts)
        sparse_vecs = embeddings.sparse_embed_texts(texts)
        vector_store.upsert_chunk_vectors(
            space["collection_name"],
            stored_chunks,
            dense_vecs,
            sparse_vectors=sparse_vecs,
        )

    return {"source": source_meta, "skipped_duplicate": skipped}


def ingest_file(
    space_id: str,
    filename: str,
    data: bytes,
    tag: str = "general",
) -> dict[str, Any]:
    text = chunking.extract_text_from_bytes(filename, data)
    return ingest_text(space_id=space_id, filename=filename, text=text, tag=tag)


def remove_source(space_id: str, source_id: str) -> bool:
    space = db.get_space(space_id)
    if not space:
        return False
    chunk_ids = db.delete_source(space_id, source_id)
    if chunk_ids:
        vector_store.delete_chunk_vectors(space["collection_name"], chunk_ids)
    return bool(chunk_ids) or True


def reindex_space(space_id: str) -> dict[str, Any]:
    space = db.get_space(space_id)
    if not space:
        raise ValueError(f"Space '{space_id}' not found")

    # Sync active embedding model badge and rebuild collection with native hybrid dense + sparse
    db.update_space(space_id, embedding_model=embeddings.active_model_label())
    space = db.get_space(space_id) or space

    sources = db.list_sources(space_id)
    vector_store.delete_collection(space["collection_name"])

    total_chunks = 0
    for src_meta in sources:
        full_src = db.get_source(space_id, src_meta["id"])
        if not full_src:
            continue
        drafts = chunking.chunk_text(
            full_src["raw_text"],
            chunk_size_tokens=space["chunk_size"],
            overlap_tokens=space["chunk_overlap"],
            source_type=full_src["source_type"],
        )
        chunk_dicts = [
            {
                "index": d.index,
                "content": d.content,
                "token_estimate": d.token_estimate,
                "heading": d.heading,
            }
            for d in drafts
        ]
        db.delete_source(space_id, full_src["id"])
        _, stored_chunks, _ = db.upsert_source_and_chunks(
            space_id=space_id,
            filename=full_src["filename"],
            source_type=full_src["source_type"],
            tag=full_src["tag"],
            sha256=full_src["sha256"],
            raw_text=full_src["raw_text"],
            chunks=chunk_dicts,
        )
        if stored_chunks:
            texts = [c["content"] for c in stored_chunks]
            dense_vecs = embeddings.embed_texts(texts)
            sparse_vecs = embeddings.sparse_embed_texts(texts)
            vector_store.upsert_chunk_vectors(
                space["collection_name"],
                stored_chunks,
                dense_vecs,
                sparse_vectors=sparse_vecs,
            )
            total_chunks += len(stored_chunks)

    return {"space_id": space_id, "sources": len(sources), "chunks": total_chunks}


def seed_default_data() -> None:
    """Create initial example spaces and Golden QA eval cases on a fresh database."""
    if db.list_spaces():
        # Backfill starter Golden QA cases on core-backend if none exist yet
        if db.get_space("core-backend") and not db.list_eval_cases("core-backend"):
            existing_files = {s["filename"] for s in db.list_sources("core-backend")}
            if "auth-middleware.md" in existing_files:
                db.create_eval_case(
                    "core-backend",
                    "How are refresh tokens rotated and revoked on reuse?",
                    "auth-middleware.md",
                )
            if "retrieval-api.md" in existing_files:
                db.create_eval_case(
                    "core-backend",
                    "How does SHA-256 deduplication prevent re-embedding unchanged files?",
                    "retrieval-api.md",
                )
        return

    model_label = embeddings.active_model_label()
    db.create_space(
        slug="core-backend",
        name="core-backend",
        description="API specs, architecture notes, and service docs isolated for coding agents.",
        embedding_model=model_label,
    )
    ingest_text(
        space_id="core-backend",
        filename="auth-middleware.md",
        tag="auth",
        text=(
            "# Auth Middleware\n\n"
            "## Token Refresh Flow\n"
            "Refresh tokens are rotated on every exchange. Reuse detection immediately "
            "revokes the full token family in Redis with a 24h audit TTL.\n\n"
            "## Rate Limiting\n"
            "Public API routes use a sliding-window token bucket limited to 120 requests/min "
            "per API key, returning HTTP 429 with Retry-After headers when exhausted."
        ),
    )
    ingest_text(
        space_id="core-backend",
        filename="retrieval-api.md",
        tag="api",
        text=(
            "# Retrieval API\n\n"
            "## Hybrid Search Endpoint\n"
            "POST /api/spaces/{slug}/retrieve combines Qdrant dense cosine search with "
            "BM25 sparse keyword scores using Reciprocal Rank Fusion (k=60).\n\n"
            "## Deduplication\n"
            "Every uploaded document is SHA-256 hashed. Re-uploading unchanged content is "
            "skipped automatically without regenerating embeddings."
        ),
    )
    db.create_eval_case(
        "core-backend",
        "How are refresh tokens rotated and revoked on reuse?",
        "auth-middleware.md",
    )
    db.create_eval_case(
        "core-backend",
        "How does SHA-256 deduplication prevent re-embedding unchanged files?",
        "retrieval-api.md",
    )

    db.create_space(
        slug="research-notes",
        name="research-notes",
        description="Paper highlights, evaluation notes, and prompt experiments.",
        embedding_model=model_label,
    )
    ingest_text(
        space_id="research-notes",
        filename="hybrid-rrf-notes.md",
        tag="eval",
        text=(
            "# Hybrid RRF Notes\n\n"
            "Reciprocal Rank Fusion (RRF) merges dense vector rankings and BM25 lexical "
            "rankings without score calibration: score(d) = sum(1 / (60 + rank(d))).\n\n"
            "Pairing RRF with structure-aware Markdown chunking keeps exact symbol lookups "
            "and semantic queries accurate inside small project spaces."
        ),
    )
