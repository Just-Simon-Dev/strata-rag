"""FastMCP server exposing Strata RAG & Long-Term Memory tools with built-in agent instructions."""

from __future__ import annotations

import argparse
import re
import time
from typing import Any, Literal

from fastmcp import FastMCP

from app import db, embeddings, ingest, memory_engine, retrieval, vector_store

DEFAULT_SPACE: str | None = None
SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-_]{0,62}$")

MCP_INSTRUCTIONS = """Strata RAG & Long-Term Memory Server Guidelines (#19):
1. Space Discovery: Call `list_spaces` at session start on unscoped servers and pass `space` explicitly on subsequent calls. Call `create_space` only after verifying no existing space fits.
2. Session Recall: For spaces storing agent memory, call `get_profile(space)` at session start for a cheap core-facts briefing, and `recall(query, space=...)` (or `spaces=[...]`) for targeted semantic/episodic/procedural memories weighted by recency and importance.
3. Document Search: Use `search_space` (supports `spaces=[...]`, `tags=[...]`, `since`/`until`, `rerank=True`, `expand_context=True`) for Markdown docs, ADRs, specs, and runbooks. Use `list_documents` to browse files without keeping manual index notes, and `get_document` only when full file text is required.
4. Saving Atomic Facts vs. Notes:
   - Prefer `remember(fact, memory_type, tags, importance, source_link)` for atomic facts, preferences, lessons (`procedural`), and session events (`episodic`). When `remember` reports `potential_duplicate`, call `supersede_memory(old_memory_id, new_fact)` to preserve history instead of duplicating or deleting.
   - Prefer `append_to_note` or `update_section` over replacing entire Markdown documents via `ingest_note`, saving tokens and preventing accidental data loss. Use `list_note_versions` / `rollback_note` to undo bad edits.
5. Safety: Never store raw API keys, tokens, or passwords (server-side secret scanning rejects them by default). Prefer `forget(memory_id)` (soft archive) or `supersede_memory` over destructive `delete_source`.
"""

mcp = FastMCP("Strata RAG", instructions=MCP_INSTRUCTIONS)


def _normalize_slug(raw: str) -> str:
    slug = re.sub(r"[^a-z0-9-_]+", "-", raw.strip().lower()).strip("-_")
    if not slug or not SLUG_RE.match(slug):
        raise ValueError("Invalid space slug (use lowercase letters, digits, '-' or '_').")
    return slug


def _resolve_space(space_id: str | None) -> str:
    if DEFAULT_SPACE:
        if space_id and space_id != DEFAULT_SPACE:
            raise PermissionError(
                f"This MCP server is scoped strictly to space '{DEFAULT_SPACE}'."
            )
        return DEFAULT_SPACE
    if not space_id:
        spaces = db.list_spaces()
        if not spaces:
            raise ValueError("No spaces exist yet.")
        return spaces[0]["id"]
    return space_id


def _resolve_spaces(space: str | None, spaces: list[str] | None) -> list[str]:
    if spaces:
        if DEFAULT_SPACE and any(s != DEFAULT_SPACE for s in spaces):
            raise PermissionError(
                f"This MCP server is scoped strictly to space '{DEFAULT_SPACE}'."
            )
        return [s for s in spaces if s.strip()]
    return [_resolve_space(space)]


def _ensure_enabled(tool_name: str, space_id: str | None = None) -> None:
    allowed, reason = db.check_mcp_tool_access(tool_name, space_id=space_id)
    if not allowed:
        raise PermissionError(reason or f"Tool '{tool_name}' is not permitted.")


# ---------------------------------------------------------------------------
# Space & Document Tools (#1–#5, #11, #15, #16)
# ---------------------------------------------------------------------------

@mcp.tool()
def list_spaces() -> list[dict[str, Any]]:
    """List available Strata project spaces and their document, chunk, and active memory counts."""
    t0 = time.perf_counter()
    _ensure_enabled("list_spaces")
    spaces = db.list_spaces()
    if DEFAULT_SPACE:
        spaces = [s for s in spaces if s["id"] == DEFAULT_SPACE]
    latency = int((time.perf_counter() - t0) * 1000)
    db.log_mcp_call("list_spaces", DEFAULT_SPACE, f"→ {len(spaces)} space(s)", latency)
    return [
        {
            "id": s["id"],
            "name": s["name"],
            "description": s["description"],
            "source_count": s["source_count"],
            "chunk_count": s["chunk_count"],
            "memory_count": s.get("memory_count", 0),
        }
        for s in spaces
    ]


@mcp.tool()
def create_space(
    name: str,
    description: str = "",
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> dict[str, Any]:
    """Create a new isolated project space with its own Qdrant collection (unscoped MCP servers only)."""
    t0 = time.perf_counter()
    _ensure_enabled("create_space")
    if DEFAULT_SPACE:
        raise PermissionError(
            f"Cannot create spaces when MCP server is scoped strictly to '{DEFAULT_SPACE}'."
        )

    slug = _normalize_slug(name)
    safe_chunk_size = max(128, min(int(chunk_size), 2048))
    safe_overlap = max(0, min(int(chunk_overlap), min(512, safe_chunk_size // 2)))

    existing = db.get_space(slug)
    if existing:
        latency = int((time.perf_counter() - t0) * 1000)
        db.log_mcp_call("create_space", slug, f'already exists "{slug}"', latency)
        return {"space": existing, "created": False}

    space = db.create_space(
        slug=slug,
        name=slug,
        description=description.strip(),
        embedding_model=embeddings.active_model_label(),
        chunk_size=safe_chunk_size,
        chunk_overlap=safe_overlap,
    )
    vector_store.ensure_collection(space["collection_name"])
    latency = int((time.perf_counter() - t0) * 1000)
    db.log_mcp_call("create_space", slug, f'created "{slug}"', latency)
    return {"space": space, "created": True}


@mcp.tool()
def list_documents(
    space: str | None = None,
    tag: str | None = None,
    updated_since: str | None = None,
) -> list[dict[str, Any]]:
    """List documents in a space with source_id, filename, tags, metadata, size_bytes, and timestamps."""
    t0 = time.perf_counter()
    target = _resolve_space(space)
    _ensure_enabled("list_documents", target)
    docs = db.list_sources(target, tag=tag, updated_since=updated_since)
    latency = int((time.perf_counter() - t0) * 1000)
    db.log_mcp_call("list_documents", target, f"→ {len(docs)} doc(s)", latency)
    return [
        {
            "source_id": d["id"],
            "filename": d["filename"],
            "source_type": d["source_type"],
            "tags": d["tags"],
            "metadata": d["metadata"],
            "size_bytes": d["size_bytes"],
            "chunk_count": d["chunk_count"],
            "created_at": d["created_at"],
            "updated_at": d["updated_at"],
        }
        for d in docs
    ]


@mcp.tool()
def search_space(
    query: str,
    space: str | None = None,
    spaces: list[str] | None = None,
    mode: Literal["hybrid", "semantic", "bm25"] = "hybrid",
    top_k: int = 5,
    rerank: bool = False,
    expand_context: bool = False,
    tag: str | None = None,
    tags: list[str] | None = None,
    since: str | None = None,
    until: str | None = None,
    max_tokens: int | None = 1800,
) -> dict[str, Any]:
    """Retrieve ranked chunks across one or multiple spaces with hybrid search, reranking, context expansion, multi-tag and date filters."""
    targets = _resolve_spaces(space, spaces)
    for sp in targets:
        _ensure_enabled("search_space", sp)
    result = retrieval.retrieve_multi(
        spaces=targets,
        query=query,
        mode=mode,
        top_k=top_k,
        rerank=rerank,
        expand_context=expand_context,
        tag=tag,
        tags=tags,
        since=since,
        until=until,
        max_tokens=max_tokens,
    )
    flags = []
    if rerank:
        flags.append("rerank")
    if expand_context:
        flags.append("+ctx")
    if len(targets) > 1:
        flags.append(f"{len(targets)}spaces")
    flag_str = f" [{' '.join(flags)}]" if flags else ""
    db.log_mcp_call(
        "search_space",
        ",".join(targets),
        f'mode={mode} top_k={top_k}{flag_str} → {len(result["results"])} hit(s)',
        result["latency_ms"],
    )
    return result


@mcp.tool()
def get_document(source_id: str, space: str | None = None) -> dict[str, Any]:
    """Fetch the full text, tags, timestamps, and metadata for a document inside a project space."""
    t0 = time.perf_counter()
    target = _resolve_space(space)
    _ensure_enabled("get_document", target)
    doc = db.get_source(target, source_id)
    if not doc:
        raise ValueError(f"Source '{source_id}' not found in space '{target}'.")
    latency = int((time.perf_counter() - t0) * 1000)
    db.log_mcp_call("get_document", target, f'id="{doc["filename"]}"', latency)
    return {
        "id": doc["id"],
        "space_id": doc["space_id"],
        "filename": doc["filename"],
        "source_type": doc["source_type"],
        "tags": doc["tags"],
        "metadata": doc["metadata"],
        "size_bytes": doc["size_bytes"],
        "created_at": doc["created_at"],
        "updated_at": doc["updated_at"],
        "content": doc["raw_text"],
    }


@mcp.tool()
def ingest_note(
    filename: str,
    content: str,
    space: str | None = None,
    tag: str = "agent-note",
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    secret_handling: Literal["reject", "redact"] = "reject",
) -> dict[str, Any]:
    """Save a new Markdown note or replace an existing note (snapshotting version history automatically)."""
    t0 = time.perf_counter()
    target = _resolve_space(space)
    _ensure_enabled("ingest_note", target)
    result = ingest.ingest_text(
        space_id=target,
        filename=filename,
        text=content,
        tag=tag,
        tags=tags,
        metadata=metadata,
        secret_handling=secret_handling,
    )
    latency = int((time.perf_counter() - t0) * 1000)
    db.log_mcp_call(
        "ingest_note",
        target,
        f'saved "{filename}" (dedup={result["skipped_duplicate"]})',
        latency,
    )
    return result


@mcp.tool()
def append_to_note(
    filename: str,
    section: str,
    text: str,
    space: str | None = None,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    secret_handling: Literal["reject", "redact"] = "reject",
) -> dict[str, Any]:
    """Append text under a specific Markdown heading in a note (creating the note/section if missing)."""
    t0 = time.perf_counter()
    target = _resolve_space(space)
    _ensure_enabled("append_to_note", target)
    result = ingest.append_to_note(
        space_id=target,
        filename=filename,
        section=section,
        text=text,
        tags=tags,
        metadata=metadata,
        secret_handling=secret_handling,
    )
    latency = int((time.perf_counter() - t0) * 1000)
    db.log_mcp_call("append_to_note", target, f'"{filename}" § "{section}"', latency)
    return result


@mcp.tool()
def update_section(
    filename: str,
    heading: str,
    content: str,
    space: str | None = None,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    secret_handling: Literal["reject", "redact"] = "reject",
) -> dict[str, Any]:
    """Replace the body under a specific Markdown heading in a note without overwriting other sections."""
    t0 = time.perf_counter()
    target = _resolve_space(space)
    _ensure_enabled("update_section", target)
    result = ingest.update_note_section(
        space_id=target,
        filename=filename,
        heading=heading,
        content=content,
        tags=tags,
        metadata=metadata,
        secret_handling=secret_handling,
    )
    latency = int((time.perf_counter() - t0) * 1000)
    db.log_mcp_call("update_section", target, f'"{filename}" § "{heading}"', latency)
    return result


@mcp.tool()
def list_note_versions(source_id: str, space: str | None = None) -> list[dict[str, Any]]:
    """List saved version history snapshots for a document so edits can be audited or rolled back."""
    t0 = time.perf_counter()
    target = _resolve_space(space)
    _ensure_enabled("list_note_versions", target)
    versions = db.list_source_versions(target, source_id)
    latency = int((time.perf_counter() - t0) * 1000)
    db.log_mcp_call("list_note_versions", target, f"source={source_id} → {len(versions)} ver(s)", latency)
    return versions


@mcp.tool()
def rollback_note(source_id: str, version_id: str, space: str | None = None) -> dict[str, Any]:
    """Restore a document to a previous version snapshot and re-embed its chunks."""
    t0 = time.perf_counter()
    target = _resolve_space(space)
    _ensure_enabled("rollback_note", target)
    result = ingest.rollback_source_to_version(target, source_id, version_id)
    latency = int((time.perf_counter() - t0) * 1000)
    db.log_mcp_call("rollback_note", target, f"source={source_id} → v{result['restored_version']}", latency)
    return result


# ---------------------------------------------------------------------------
# First-Class Atomic Memory Tools (#6–#10, #12–#15, #18)
# ---------------------------------------------------------------------------

@mcp.tool()
def remember(
    fact: str,
    space: str | None = None,
    memory_type: Literal["semantic", "episodic", "procedural", "profile"] = "semantic",
    tags: list[str] | None = None,
    importance: float = 0.6,
    source_link: str | None = None,
    expires_at: str | None = None,
    metadata: dict[str, Any] | None = None,
    on_duplicate: Literal["warn", "supersede", "allow"] = "warn",
    secret_handling: Literal["reject", "redact"] = "reject",
) -> dict[str, Any]:
    """Store an atomic memory fact with automatic semantic duplicate/conflict detection and secret filtering."""
    t0 = time.perf_counter()
    target = _resolve_space(space)
    _ensure_enabled("remember", target)
    result = memory_engine.remember(
        space_id=target,
        fact=fact,
        memory_type=memory_type,
        tags=tags,
        importance=importance,
        source_link=source_link,
        expires_at=expires_at,
        metadata=metadata,
        on_duplicate=on_duplicate,
        secret_handling=secret_handling,
    )
    latency = int((time.perf_counter() - t0) * 1000)
    db.log_mcp_call("remember", target, f"[{memory_type}] status={result['status']}", latency)
    return result


@mcp.tool()
def recall(
    query: str,
    space: str | None = None,
    spaces: list[str] | None = None,
    memory_types: list[str] | None = None,
    tags: list[str] | None = None,
    top_k: int = 8,
    since: str | None = None,
    until: str | None = None,
    include_superseded: bool = False,
    recency_weight: float = 0.2,
    importance_weight: float = 0.2,
) -> dict[str, Any]:
    """Recall atomic memories across one or multiple spaces ranked by relevance × recency decay × importance."""
    targets = _resolve_spaces(space, spaces)
    for sp in targets:
        _ensure_enabled("recall", sp)
    result = memory_engine.recall(
        query=query,
        spaces=targets,
        memory_types=memory_types,
        tags=tags,
        top_k=top_k,
        since=since,
        until=until,
        include_superseded=include_superseded,
        recency_weight=recency_weight,
        importance_weight=importance_weight,
    )
    db.log_mcp_call(
        "recall",
        ",".join(targets),
        f'top_k={top_k} → {len(result["results"])} mem(s)',
        result["latency_ms"],
    )
    return result


@mcp.tool()
def supersede_memory(
    old_memory_id: str,
    new_fact: str,
    space: str | None = None,
    memory_type: Literal["semantic", "episodic", "procedural", "profile"] | None = None,
    tags: list[str] | None = None,
    importance: float | None = None,
    source_link: str | None = None,
    expires_at: str | None = None,
    secret_handling: Literal["reject", "redact"] = "reject",
) -> dict[str, Any]:
    """Replace an outdated memory fact with a new one while preserving lineage history."""
    t0 = time.perf_counter()
    target = _resolve_space(space)
    _ensure_enabled("supersede_memory", target)
    result = memory_engine.supersede_memory(
        space_id=target,
        old_memory_id=old_memory_id,
        new_fact=new_fact,
        memory_type=memory_type,
        tags=tags,
        importance=importance,
        source_link=source_link,
        expires_at=expires_at,
        secret_handling=secret_handling,
    )
    latency = int((time.perf_counter() - t0) * 1000)
    db.log_mcp_call("supersede_memory", target, f"{old_memory_id[:8]} → {result['memory']['id'][:8]}", latency)
    return result


@mcp.tool()
def forget(
    memory_id: str,
    space: str | None = None,
    hard: bool = False,
) -> dict[str, Any]:
    """Archive (soft-delete by default) or permanently remove a memory fact by ID."""
    t0 = time.perf_counter()
    target = _resolve_space(space)
    _ensure_enabled("forget", target)
    if hard:
        # Hard delete additionally respects delete_source space restrictions if configured
        _ensure_enabled("delete_source", target)
    result = memory_engine.forget(space_id=target, memory_id=memory_id, hard=hard)
    latency = int((time.perf_counter() - t0) * 1000)
    db.log_mcp_call("forget", target, f"{memory_id[:8]} ({result['mode']})", latency)
    return result


@mcp.tool()
def get_profile(space: str | None = None, max_items: int = 20) -> dict[str, Any]:
    """Fetch a compact, always-current briefing of profile facts, core knowledge, and recent episodes with zero search cost."""
    t0 = time.perf_counter()
    target = _resolve_space(space)
    _ensure_enabled("get_profile", target)
    result = memory_engine.get_profile(space_id=target, max_items=max_items)
    latency = int((time.perf_counter() - t0) * 1000)
    db.log_mcp_call("get_profile", target, f"→ {result['total_active_memories']} active mem(s)", latency)
    return result


@mcp.tool()
def consolidate_memories(
    space: str | None = None,
    older_than_days: int = 30,
    similarity_threshold: float = 0.88,
) -> dict[str, Any]:
    """Archive expired memories, merge near-duplicates, and roll up old episodic memories into monthly summaries."""
    t0 = time.perf_counter()
    target = _resolve_space(space)
    _ensure_enabled("consolidate_memories", target)
    result = memory_engine.consolidate_memories(
        space_id=target,
        older_than_days=older_than_days,
        similarity_threshold=similarity_threshold,
    )
    latency = int((time.perf_counter() - t0) * 1000)
    db.log_mcp_call(
        "consolidate_memories",
        target,
        f"exp={result['expired_archived']} dup={result['duplicates_merged']} ep={result['episodes_consolidated']}",
        latency,
    )
    return result


@mcp.tool()
def delete_source(source_id: str, space: str | None = None) -> dict[str, Any]:
    """Permanently remove a document and all of its vectors from a project space (destructive)."""
    t0 = time.perf_counter()
    target = _resolve_space(space)
    _ensure_enabled("delete_source", target)
    doc = db.get_source(target, source_id)
    if not doc:
        raise ValueError(f"Source '{source_id}' not found in space '{target}'.")
    ingest.remove_source(target, source_id)
    latency = int((time.perf_counter() - t0) * 1000)
    db.log_mcp_call("delete_source", target, f'deleted "{doc["filename"]}"', latency)
    return {"deleted": source_id, "filename": doc["filename"], "space_id": target}


def main() -> None:
    global DEFAULT_SPACE
    parser = argparse.ArgumentParser(description="Run Strata RAG MCP server")
    parser.add_argument("--space", default=None, help="Scope all tools to a single space slug")
    args = parser.parse_args()

    db.init_db()
    ingest.seed_default_data()
    DEFAULT_SPACE = args.space
    mcp.run()


if __name__ == "__main__":
    main()
