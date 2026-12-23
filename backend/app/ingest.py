"""Document ingestion, partial section edits, version rollback, and space re-indexing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app import chunking, db, embeddings, markdown_ops, security, vector_store


def ingest_text(
    space_id: str,
    filename: str,
    text: str,
    tag: str = "general",
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    source_type: str | None = None,
    change_summary: str = "Updated document",
    secret_handling: str | None = None,
) -> dict[str, Any]:
    space = db.get_space(space_id)
    if not space:
        raise ValueError(f"Space '{space_id}' not found")

    scan = security.scan_or_filter_secrets(text, mode=secret_handling)
    cleaned_text = scan.cleaned_text

    resolved_type = source_type or chunking.detect_source_type(filename)
    norm_tags = db.normalize_tags(tags, primary_tag=tag)
    digest = chunking.sha256_text(cleaned_text)
    drafts = chunking.chunk_text(
        cleaned_text,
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

    source_meta, stored_chunks, skipped, old_chunk_ids = db.upsert_source_and_chunks(
        space_id=space_id,
        filename=filename,
        source_type=resolved_type,
        tags=norm_tags,
        sha256=digest,
        raw_text=cleaned_text,
        chunks=chunk_dicts,
        metadata=metadata,
        change_summary=change_summary,
    )

    if not skipped:
        new_ids = {c["id"] for c in stored_chunks}
        stale_ids = [cid for cid in old_chunk_ids if cid not in new_ids]
        if stale_ids:
            vector_store.delete_chunk_vectors(space["collection_name"], stale_ids)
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

    return {
        "source": source_meta,
        "skipped_duplicate": skipped,
        "redacted_secrets": scan.detected_types if scan.redacted else [],
    }


def append_to_note(
    space_id: str,
    filename: str,
    section: str,
    text: str,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    secret_handling: str | None = None,
) -> dict[str, Any]:
    """Append text under a Markdown section without reading/replacing the full document (#3)."""
    existing = db.find_source_by_filename(space_id, filename)
    base_text = existing["raw_text"] if existing else ""
    default_title = Path(filename).stem.replace("-", " ").title()
    merged = markdown_ops.append_to_markdown_section(
        existing_text=base_text,
        section=section,
        text_to_append=text,
        default_title=None if existing else default_title,
    )
    resolved_tags = tags if tags is not None else (existing["tags"] if existing else ["agent-note"])
    return ingest_text(
        space_id=space_id,
        filename=filename,
        text=merged,
        tags=resolved_tags,
        metadata=metadata,
        change_summary=f"Appended to section '{section}'",
        secret_handling=secret_handling,
    )


def update_note_section(
    space_id: str,
    filename: str,
    heading: str,
    content: str,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    secret_handling: str | None = None,
) -> dict[str, Any]:
    """Replace a specific Markdown heading section in place (#3)."""
    existing = db.find_source_by_filename(space_id, filename)
    base_text = existing["raw_text"] if existing else ""
    default_title = Path(filename).stem.replace("-", " ").title()
    merged = markdown_ops.update_markdown_section(
        existing_text=base_text,
        heading=heading,
        new_content=content,
        default_title=None if existing else default_title,
    )
    resolved_tags = tags if tags is not None else (existing["tags"] if existing else ["agent-note"])
    return ingest_text(
        space_id=space_id,
        filename=filename,
        text=merged,
        tags=resolved_tags,
        metadata=metadata,
        change_summary=f"Updated section '{heading}'",
        secret_handling=secret_handling,
    )


def rollback_source_to_version(
    space_id: str,
    source_id: str,
    version_id: str,
) -> dict[str, Any]:
    """Restore a document to a saved snapshot and re-embed (#16)."""
    src = db.get_source(space_id, source_id)
    if not src:
        raise ValueError(f"Source '{source_id}' not found in space '{space_id}'")
    ver = db.get_source_version(space_id, source_id, version_id)
    if not ver:
        raise ValueError(f"Version '{version_id}' not found for source '{source_id}'")

    res = ingest_text(
        space_id=space_id,
        filename=src["filename"],
        text=ver["raw_text"],
        tags=ver["tags"],
        metadata=ver["metadata"],
        source_type=src["source_type"],
        change_summary=f"Rolled back to version #{ver['version_num']}",
        secret_handling="off",
    )
    return {**res, "restored_version": ver["version_num"]}


def ingest_file(
    space_id: str,
    filename: str,
    data: bytes,
    tag: str = "general",
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    text = chunking.extract_text_from_bytes(filename, data)
    # Uploaded reference files default to secret_handling="off" unless configured otherwise
    return ingest_text(
        space_id=space_id,
        filename=filename,
        text=text,
        tag=tag,
        tags=tags,
        metadata=metadata,
        secret_handling="off",
    )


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

    db.update_space(space_id, embedding_model=embeddings.active_model_label())
    space = db.get_space(space_id) or space

    sources = db.list_sources(space_id)
    vector_store.delete_collection(space["collection_name"])

    total_chunks = 0
    for src_meta in sources:
        full_src = db.get_source(space_id, src_meta["id"])
        if not full_src:
            continue
        versions = db.list_source_versions(space_id, full_src["id"])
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
        # Force chunk rewrite without losing version history when versions are empty
        if not versions:
            db.delete_source(space_id, full_src["id"])
        else:
            # Clear chunks in-place so foreign-keyed source_versions remain intact
            with db.get_conn() as conn:
                conn.execute("DELETE FROM chunks WHERE source_id = ?", (full_src["id"],))
                conn.execute("UPDATE sources SET sha256 = '' WHERE id = ?", (full_src["id"],))

        _, stored_chunks, _, _ = db.upsert_source_and_chunks(
            space_id=space_id,
            filename=full_src["filename"],
            source_type=full_src["source_type"],
            tags=full_src["tags"],
            sha256=full_src["sha256"],
            raw_text=full_src["raw_text"],
            chunks=chunk_dicts,
            metadata=full_src["metadata"],
            record_history=False,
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

    # Also rebuild memory vectors for this space
    mem_col = vector_store.memory_collection_name(space_id)
    vector_store.delete_collection(mem_col)
    memories = db.list_memories(
        space_id,
        include_superseded=True,
        include_archived=True,
        include_expired=True,
        limit=1000,
    )
    if memories:
        facts = [m["fact"] for m in memories]
        m_dense = embeddings.embed_texts(facts)
        m_sparse = embeddings.sparse_embed_texts(facts)
        for mem, dv, sv in zip(memories, m_dense, m_sparse):
            vector_store.upsert_memory_point(space_id, mem, dv, sv)

    return {
        "space_id": space_id,
        "sources": len(sources),
        "chunks": total_chunks,
        "memories": len(memories),
    }


def seed_default_data() -> None:
    """Create initial example spaces and Golden QA eval cases on a fresh database."""
    if db.list_spaces():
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
        tags=["auth", "security"],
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
        tags=["api", "rag"],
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
        tags=["eval", "papers"],
        text=(
            "# Hybrid RRF Notes\n\n"
            "Reciprocal Rank Fusion (RRF) merges dense vector rankings and BM25 lexical "
            "rankings without score calibration: score(d) = sum(1 / (60 + rank(d))).\n\n"
            "Pairing RRF with structure-aware Markdown chunking keeps exact symbol lookups "
            "and semantic queries accurate inside small project spaces."
        ),
    )
