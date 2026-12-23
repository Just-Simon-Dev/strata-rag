"""FastMCP server exposing scoped Strata RAG tools to AI agents."""

from __future__ import annotations

import argparse
import re
import time
from typing import Any, Literal

from fastmcp import FastMCP

from app import db, embeddings, ingest, retrieval, vector_store

DEFAULT_SPACE: str | None = None
SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-_]{0,62}$")

mcp = FastMCP("Strata RAG")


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


def _ensure_enabled(tool_name: str) -> None:
    if not db.is_mcp_tool_enabled(tool_name):
        raise PermissionError(f"Tool '{tool_name}' is disabled in Strata MCP settings.")


@mcp.tool()
def list_spaces() -> list[dict[str, Any]]:
    """List available Strata project spaces and their document/chunk counts."""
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
def search_space(
    query: str,
    space: str | None = None,
    mode: Literal["hybrid", "semantic", "bm25"] = "hybrid",
    top_k: int = 5,
    rerank: bool = False,
    expand_context: bool = False,
    tag: str | None = None,
    max_tokens: int | None = 1800,
) -> dict[str, Any]:
    """Retrieve ranked chunks from a project space using hybrid search, optional cross-encoder reranking, and adjacent-chunk context expansion."""
    _ensure_enabled("search_space")
    target = _resolve_space(space)
    result = retrieval.retrieve(
        space_id=target,
        query=query,
        mode=mode,
        top_k=top_k,
        rerank=rerank,
        expand_context=expand_context,
        tag=tag,
        max_tokens=max_tokens,
    )
    flags = []
    if rerank:
        flags.append("rerank")
    if expand_context:
        flags.append("+ctx")
    flag_str = f" [{' '.join(flags)}]" if flags else ""
    db.log_mcp_call(
        "search_space",
        target,
        f'mode={mode} top_k={top_k}{flag_str} → {len(result["results"])} hit(s)',
        result["latency_ms"],
    )
    return result


@mcp.tool()
def get_document(source_id: str, space: str | None = None) -> dict[str, Any]:
    """Fetch the full text and metadata for a document inside a project space."""
    t0 = time.perf_counter()
    _ensure_enabled("get_document")
    target = _resolve_space(space)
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
        "tag": doc["tag"],
        "content": doc["raw_text"],
    }


@mcp.tool()
def ingest_note(
    filename: str,
    content: str,
    space: str | None = None,
    tag: str = "agent-note",
) -> dict[str, Any]:
    """Save a new Markdown note or update an existing note inside a project space."""
    t0 = time.perf_counter()
    _ensure_enabled("ingest_note")
    target = _resolve_space(space)
    result = ingest.ingest_text(space_id=target, filename=filename, text=content, tag=tag)
    latency = int((time.perf_counter() - t0) * 1000)
    db.log_mcp_call(
        "ingest_note",
        target,
        f'saved "{filename}" (dedup={result["skipped_duplicate"]})',
        latency,
    )
    return result


@mcp.tool()
def delete_source(source_id: str, space: str | None = None) -> dict[str, Any]:
    """Remove a document and all of its vectors from a project space (destructive)."""
    t0 = time.perf_counter()
    _ensure_enabled("delete_source")
    target = _resolve_space(space)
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
