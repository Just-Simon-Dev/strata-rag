"""SQLite metadata store for Strata spaces, sources, versions, memories, evals, and MCP state."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

from app.config import SQLITE_PATH

MAX_VERSIONS_PER_SOURCE = 25


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_tags(tags: list[str] | None = None, primary_tag: str | None = None) -> list[str]:
    seen: list[str] = []
    raw_items: list[str] = []
    if tags:
        for item in tags:
            if isinstance(item, str):
                raw_items.extend(part.strip().lower() for part in item.split(","))
    if primary_tag:
        raw_items.extend(part.strip().lower() for part in primary_tag.split(","))
    for tok in raw_items:
        cleaned = tok.lstrip("#").strip()
        if cleaned and cleaned not in seen:
            seen.append(cleaned)
    return seen or ["general"]


DEFAULT_MCP_TOOLS = [
    ("list_spaces", "List available project spaces and document/memory counts", 1),
    ("create_space", "Create a new isolated project space (unscoped MCP only)", 1),
    ("list_documents", "List documents in a space with tags, timestamps, and sizes", 1),
    ("search_space", "Hybrid semantic + BM25 retrieval across one or multiple spaces", 1),
    ("get_document", "Fetch full source text and metadata by document ID", 1),
    ("ingest_note", "Save or replace a Markdown note with tags and metadata", 1),
    ("append_to_note", "Append text under a Markdown section without reading full file", 1),
    ("update_section", "Replace a specific Markdown heading section in place", 1),
    ("list_note_versions", "List saved version history snapshots for a document", 1),
    ("rollback_note", "Restore a document to a previous version snapshot", 1),
    ("remember", "Store an atomic memory fact (semantic, episodic, procedural, profile)", 1),
    ("recall", "Retrieve ranked memories weighted by relevance, recency, and importance", 1),
    ("supersede_memory", "Replace an outdated memory fact while keeping lineage history", 1),
    ("forget", "Archive (soft-delete) or remove a memory by ID", 1),
    ("get_profile", "Fetch a compact always-current profile & core facts briefing", 1),
    ("consolidate_memories", "Summarize old episodes, expire TTL facts, and merge duplicates", 1),
    ("delete_source", "Permanently remove a document and its vectors (destructive)", 0),
]


@contextmanager
def get_conn() -> Iterator[sqlite3.Connection]:
    SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(SQLITE_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, definition: str) -> None:
    existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    if column not in existing:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS spaces (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                collection_name TEXT NOT NULL,
                embedding_model TEXT NOT NULL DEFAULT 'BAAI/bge-small-en-v1.5 · 384d',
                chunk_size INTEGER NOT NULL DEFAULT 512,
                chunk_overlap INTEGER NOT NULL DEFAULT 64,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sources (
                id TEXT PRIMARY KEY,
                space_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                source_type TEXT NOT NULL,
                tag TEXT NOT NULL DEFAULT 'general',
                tags_json TEXT NOT NULL DEFAULT '[]',
                metadata_json TEXT NOT NULL DEFAULT '{}',
                size_bytes INTEGER NOT NULL DEFAULT 0,
                sha256 TEXT NOT NULL,
                raw_text TEXT NOT NULL,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'Indexed',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (space_id) REFERENCES spaces(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS source_versions (
                id TEXT PRIMARY KEY,
                source_id TEXT NOT NULL,
                space_id TEXT NOT NULL,
                version_num INTEGER NOT NULL,
                raw_text TEXT NOT NULL,
                tags_json TEXT NOT NULL DEFAULT '[]',
                metadata_json TEXT NOT NULL DEFAULT '{}',
                change_summary TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                FOREIGN KEY (source_id) REFERENCES sources(id) ON DELETE CASCADE,
                FOREIGN KEY (space_id) REFERENCES spaces(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS chunks (
                id TEXT PRIMARY KEY,
                source_id TEXT NOT NULL,
                space_id TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                heading TEXT,
                content TEXT NOT NULL,
                token_estimate INTEGER NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (source_id) REFERENCES sources(id) ON DELETE CASCADE,
                FOREIGN KEY (space_id) REFERENCES spaces(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                space_id TEXT NOT NULL,
                fact TEXT NOT NULL,
                memory_type TEXT NOT NULL DEFAULT 'semantic',
                tags_json TEXT NOT NULL DEFAULT '[]',
                importance REAL NOT NULL DEFAULT 0.6,
                source_link TEXT,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                superseded_by TEXT,
                supersedes_id TEXT,
                archived INTEGER NOT NULL DEFAULT 0,
                expires_at TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (space_id) REFERENCES spaces(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS eval_cases (
                id TEXT PRIMARY KEY,
                space_id TEXT NOT NULL,
                question TEXT NOT NULL,
                expected_filename TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (space_id) REFERENCES spaces(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS mcp_tools (
                name TEXT PRIMARY KEY,
                description TEXT NOT NULL,
                enabled INTEGER NOT NULL DEFAULT 1,
                allowed_spaces_json TEXT NOT NULL DEFAULT '[]'
            );

            CREATE TABLE IF NOT EXISTS mcp_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                tool TEXT NOT NULL,
                space_id TEXT,
                detail TEXT NOT NULL,
                latency_ms INTEGER NOT NULL DEFAULT 0
            );
            """
        )

        # Safe migrations for pre-v0.3 databases
        _ensure_column(conn, "sources", "tags_json", "TEXT NOT NULL DEFAULT '[]'")
        _ensure_column(conn, "sources", "metadata_json", "TEXT NOT NULL DEFAULT '{}'")
        _ensure_column(conn, "sources", "size_bytes", "INTEGER NOT NULL DEFAULT 0")
        _ensure_column(conn, "mcp_tools", "allowed_spaces_json", "TEXT NOT NULL DEFAULT '[]'")

        # Backfill tags_json & size_bytes on legacy sources if needed
        legacy_rows = conn.execute(
            "SELECT id, tag, tags_json, raw_text, size_bytes FROM sources WHERE tags_json = '[]' OR size_bytes = 0"
        ).fetchall()
        for r in legacy_rows:
            tags = json.loads(r["tags_json"] or "[]") or normalize_tags(primary_tag=r["tag"])
            sz = len((r["raw_text"] or "").encode("utf-8"))
            conn.execute(
                "UPDATE sources SET tags_json = ?, size_bytes = ? WHERE id = ?",
                (json.dumps(tags), sz, r["id"]),
            )

        for name, desc, enabled in DEFAULT_MCP_TOOLS:
            conn.execute(
                "INSERT OR IGNORE INTO mcp_tools (name, description, enabled, allowed_spaces_json) VALUES (?, ?, ?, '[]')",
                (name, desc, enabled),
            )


def _hydrate_source_row(row: sqlite3.Row, include_raw: bool = False) -> dict[str, Any]:
    d = dict(row)
    tags = json.loads(d.pop("tags_json", "[]") or "[]")
    if not tags and d.get("tag"):
        tags = [d["tag"]]
    d["tags"] = tags
    d["tag"] = tags[0] if tags else d.get("tag", "general")
    d["metadata"] = json.loads(d.pop("metadata_json", "{}") or "{}")
    if not include_raw:
        d.pop("raw_text", None)
    return d


def _hydrate_memory_row(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    d["tags"] = json.loads(d.pop("tags_json", "[]") or "[]")
    d["metadata"] = json.loads(d.pop("metadata_json", "{}") or "{}")
    d["archived"] = bool(d.get("archived", 0))
    return d


# ---------------------------------------------------------------------------
# Spaces
# ---------------------------------------------------------------------------

def list_spaces() -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT s.*,
                   COALESCE((SELECT COUNT(*) FROM sources src WHERE src.space_id = s.id), 0) AS source_count,
                   COALESCE((SELECT SUM(src.chunk_count) FROM sources src WHERE src.space_id = s.id), 0) AS chunk_count,
                   COALESCE((SELECT COUNT(*) FROM memories m WHERE m.space_id = s.id AND m.archived = 0 AND m.superseded_by IS NULL), 0) AS memory_count
            FROM spaces s
            ORDER BY s.created_at ASC
            """
        ).fetchall()
        return [dict(r) for r in rows]


def get_space(space_id: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT s.*,
                   COALESCE((SELECT COUNT(*) FROM sources src WHERE src.space_id = s.id), 0) AS source_count,
                   COALESCE((SELECT SUM(src.chunk_count) FROM sources src WHERE src.space_id = s.id), 0) AS chunk_count,
                   COALESCE((SELECT COUNT(*) FROM memories m WHERE m.space_id = s.id AND m.archived = 0 AND m.superseded_by IS NULL), 0) AS memory_count
            FROM spaces s
            WHERE s.id = ?
            """,
            (space_id,),
        ).fetchone()
        return dict(row) if row else None


def create_space(
    slug: str,
    name: str,
    description: str,
    embedding_model: str,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> dict[str, Any]:
    now = utc_now_iso()
    collection = f"space_{slug.replace('-', '_')}"
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO spaces (id, name, description, collection_name, embedding_model, chunk_size, chunk_overlap, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (slug, name, description, collection, embedding_model, chunk_size, chunk_overlap, now, now),
        )
    return get_space(slug)  # type: ignore[return-value]


def update_space(space_id: str, **fields: Any) -> dict[str, Any] | None:
    allowed = {"name", "description", "embedding_model", "chunk_size", "chunk_overlap"}
    updates = {k: v for k, v in fields.items() if k in allowed and v is not None}
    if not updates:
        return get_space(space_id)
    updates["updated_at"] = utc_now_iso()
    set_clause = ", ".join(f"{k} = ?" for k in updates)
    with get_conn() as conn:
        conn.execute(
            f"UPDATE spaces SET {set_clause} WHERE id = ?",
            (*updates.values(), space_id),
        )
    return get_space(space_id)


def delete_space(space_id: str) -> bool:
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM spaces WHERE id = ?", (space_id,))
        return cur.rowcount > 0


# ---------------------------------------------------------------------------
# Sources, Chunks & Version History (#2, #4, #16)
# ---------------------------------------------------------------------------

def list_sources(
    space_id: str,
    tag: str | None = None,
    updated_since: str | None = None,
) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT id, space_id, filename, source_type, tag, tags_json, metadata_json,
                   size_bytes, sha256, chunk_count, status, created_at, updated_at
            FROM sources
            WHERE space_id = ?
            ORDER BY updated_at DESC
            """,
            (space_id,),
        ).fetchall()
    items = [_hydrate_source_row(r, include_raw=False) for r in rows]
    if tag:
        needle = tag.strip().lower().lstrip("#")
        items = [s for s in items if needle in s["tags"]]
    if updated_since:
        items = [s for s in items if s["updated_at"] >= updated_since]
    return items


def list_sources_with_text(space_id: str) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM sources WHERE space_id = ? ORDER BY filename ASC",
            (space_id,),
        ).fetchall()
        return [_hydrate_source_row(r, include_raw=True) for r in rows]


def get_source(space_id: str, source_id: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM sources WHERE space_id = ? AND id = ?",
            (space_id, source_id),
        ).fetchone()
        return _hydrate_source_row(row, include_raw=True) if row else None


def find_source_by_filename(space_id: str, filename: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM sources WHERE space_id = ? AND filename = ?",
            (space_id, filename),
        ).fetchone()
        return _hydrate_source_row(row, include_raw=True) if row else None


def _record_source_version(
    conn: sqlite3.Connection,
    source_row: dict[str, Any],
    change_summary: str,
) -> None:
    row = conn.execute(
        "SELECT COALESCE(MAX(version_num), 0) AS max_v FROM source_versions WHERE source_id = ?",
        (source_row["id"],),
    ).fetchone()
    next_v = int(row["max_v"]) + 1
    vid = uuid.uuid4().hex[:12]
    conn.execute(
        """
        INSERT INTO source_versions (id, source_id, space_id, version_num, raw_text, tags_json, metadata_json, change_summary, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            vid,
            source_row["id"],
            source_row["space_id"],
            next_v,
            source_row["raw_text"],
            json.dumps(source_row.get("tags") or ["general"]),
            json.dumps(source_row.get("metadata") or {}),
            change_summary,
            utc_now_iso(),
        ),
    )
    # Prune oldest snapshots past MAX_VERSIONS_PER_SOURCE
    conn.execute(
        """
        DELETE FROM source_versions
        WHERE source_id = ? AND id NOT IN (
            SELECT id FROM source_versions WHERE source_id = ? ORDER BY version_num DESC LIMIT ?
        )
        """,
        (source_row["id"], source_row["id"], MAX_VERSIONS_PER_SOURCE),
    )


def list_source_versions(space_id: str, source_id: str) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT id, source_id, space_id, version_num, tags_json, metadata_json,
                   change_summary, LENGTH(raw_text) AS char_length, created_at
            FROM source_versions
            WHERE space_id = ? AND source_id = ?
            ORDER BY version_num DESC
            """,
            (space_id, source_id),
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["tags"] = json.loads(d.pop("tags_json", "[]") or "[]")
            d["metadata"] = json.loads(d.pop("metadata_json", "{}") or "{}")
            out.append(d)
        return out


def get_source_version(space_id: str, source_id: str, version_id: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT * FROM source_versions
            WHERE space_id = ? AND source_id = ? AND id = ?
            """,
            (space_id, source_id, version_id),
        ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["tags"] = json.loads(d.pop("tags_json", "[]") or "[]")
        d["metadata"] = json.loads(d.pop("metadata_json", "{}") or "{}")
        return d


def upsert_source_and_chunks(
    space_id: str,
    filename: str,
    source_type: str,
    tags: list[str],
    sha256: str,
    raw_text: str,
    chunks: list[dict[str, Any]],
    metadata: dict[str, Any] | None = None,
    change_summary: str = "Updated document",
    record_history: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]], bool, list[str]]:
    """Insert or update a source and replace its chunks.

    Returns (source_dict, stored_chunks, skipped_duplicate, old_chunk_ids).
    """
    existing = find_source_by_filename(space_id, filename)
    now = utc_now_iso()
    norm_tags = normalize_tags(tags)
    primary_tag = norm_tags[0]
    merged_meta = {**(existing["metadata"] if existing else {}), **(metadata or {})}
    size_bytes = len(raw_text.encode("utf-8"))

    if (
        existing
        and existing["sha256"] == sha256
        and existing["tags"] == norm_tags
        and existing["metadata"] == merged_meta
    ):
        stored = get_chunks_for_source(space_id, existing["id"])
        meta = {k: v for k, v in existing.items() if k != "raw_text"}
        return meta, stored, True, []

    source_id = existing["id"] if existing else uuid.uuid4().hex[:12]
    created_at = existing["created_at"] if existing else now
    old_chunk_ids: list[str] = []

    with get_conn() as conn:
        if existing:
            if record_history and existing["raw_text"] != raw_text:
                _record_source_version(conn, existing, change_summary)
            prev_rows = conn.execute(
                "SELECT id FROM chunks WHERE source_id = ?", (source_id,)
            ).fetchall()
            old_chunk_ids = [r["id"] for r in prev_rows]
            conn.execute("DELETE FROM chunks WHERE source_id = ?", (source_id,))
            conn.execute(
                """
                UPDATE sources
                SET source_type = ?, tag = ?, tags_json = ?, metadata_json = ?, size_bytes = ?,
                    sha256 = ?, raw_text = ?, chunk_count = ?, status = 'Indexed', updated_at = ?
                WHERE id = ?
                """,
                (
                    source_type,
                    primary_tag,
                    json.dumps(norm_tags),
                    json.dumps(merged_meta),
                    size_bytes,
                    sha256,
                    raw_text,
                    len(chunks),
                    now,
                    source_id,
                ),
            )
        else:
            conn.execute(
                """
                INSERT INTO sources (
                    id, space_id, filename, source_type, tag, tags_json, metadata_json,
                    size_bytes, sha256, raw_text, chunk_count, status, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'Indexed', ?, ?)
                """,
                (
                    source_id,
                    space_id,
                    filename,
                    source_type,
                    primary_tag,
                    json.dumps(norm_tags),
                    json.dumps(merged_meta),
                    size_bytes,
                    sha256,
                    raw_text,
                    len(chunks),
                    created_at,
                    now,
                ),
            )

        stored_chunks: list[dict[str, Any]] = []
        for ch in chunks:
            chunk_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{space_id}:{source_id}:{ch['index']}"))
            chunk_meta = {
                "filename": filename,
                "source_type": source_type,
                "tag": primary_tag,
                "tags": norm_tags,
                "heading": ch.get("heading"),
                "created_at": created_at,
                "updated_at": now,
                "expires_at": merged_meta.get("expires_at"),
                "source_link": merged_meta.get("source_link"),
                "custom_metadata": merged_meta,
            }
            conn.execute(
                """
                INSERT INTO chunks (id, source_id, space_id, chunk_index, heading, content, token_estimate, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    chunk_id,
                    source_id,
                    space_id,
                    ch["index"],
                    ch.get("heading"),
                    ch["content"],
                    ch["token_estimate"],
                    json.dumps(chunk_meta),
                ),
            )
            stored_chunks.append(
                {
                    "id": chunk_id,
                    "source_id": source_id,
                    "space_id": space_id,
                    "chunk_index": ch["index"],
                    "heading": ch.get("heading"),
                    "content": ch["content"],
                    "token_estimate": ch["token_estimate"],
                    "metadata": chunk_meta,
                }
            )

        conn.execute("UPDATE spaces SET updated_at = ? WHERE id = ?", (now, space_id))

    source_row = get_source(space_id, source_id)
    assert source_row is not None
    source_meta = {k: v for k, v in source_row.items() if k != "raw_text"}
    return source_meta, stored_chunks, False, old_chunk_ids


def delete_source(space_id: str, source_id: str) -> list[str]:
    """Delete a source and return the removed chunk IDs for vector cleanup."""
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT id FROM chunks WHERE space_id = ? AND source_id = ?",
            (space_id, source_id),
        ).fetchall()
        chunk_ids = [r["id"] for r in rows]
        conn.execute(
            "DELETE FROM sources WHERE space_id = ? AND id = ?",
            (space_id, source_id),
        )
        conn.execute("UPDATE spaces SET updated_at = ? WHERE id = ?", (utc_now_iso(), space_id))
        return chunk_ids


def get_chunks_for_source(space_id: str, source_id: str) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT id, source_id, space_id, chunk_index, heading, content, token_estimate, metadata_json
            FROM chunks
            WHERE space_id = ? AND source_id = ?
            ORDER BY chunk_index ASC
            """,
            (space_id, source_id),
        ).fetchall()
        result = []
        for r in rows:
            d = dict(r)
            d["metadata"] = json.loads(d.pop("metadata_json"))
            result.append(d)
        return result


def get_neighbor_chunks(
    space_id: str,
    source_id: str,
    center_index: int,
    radius: int = 1,
) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT chunk_index, heading, content, token_estimate
            FROM chunks
            WHERE space_id = ? AND source_id = ? AND chunk_index BETWEEN ? AND ?
            ORDER BY chunk_index ASC
            """,
            (space_id, source_id, max(0, center_index - radius), center_index + radius),
        ).fetchall()
        return [dict(r) for r in rows]


def get_all_chunks_for_space(space_id: str) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT id, source_id, space_id, chunk_index, heading, content, token_estimate, metadata_json
            FROM chunks
            WHERE space_id = ?
            ORDER BY source_id ASC, chunk_index ASC
            """,
            (space_id,),
        ).fetchall()
        result = []
        for r in rows:
            d = dict(r)
            d["metadata"] = json.loads(d.pop("metadata_json"))
            result.append(d)
        return result


# ---------------------------------------------------------------------------
# Atomic Memories (#6–#10, #12, #13, #15, #17, #18)
# ---------------------------------------------------------------------------

def create_memory_row(
    space_id: str,
    fact: str,
    memory_type: str = "semantic",
    tags: list[str] | None = None,
    importance: float = 0.6,
    source_link: str | None = None,
    metadata: dict[str, Any] | None = None,
    supersedes_id: str | None = None,
    expires_at: str | None = None,
    memory_id: str | None = None,
    created_at: str | None = None,
) -> dict[str, Any]:
    mid = memory_id or str(uuid.uuid4())
    now = utc_now_iso()
    c_at = created_at or now
    norm_tags = normalize_tags(tags, primary_tag=memory_type)
    clamped_imp = round(max(0.0, min(float(importance), 1.0)), 3)

    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO memories (
                id, space_id, fact, memory_type, tags_json, importance, source_link,
                metadata_json, superseded_by, supersedes_id, archived, expires_at, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, 0, ?, ?, ?)
            """,
            (
                mid,
                space_id,
                fact.strip(),
                memory_type,
                json.dumps(norm_tags),
                clamped_imp,
                source_link,
                json.dumps(metadata or {}),
                supersedes_id,
                expires_at,
                c_at,
                now,
            ),
        )
        conn.execute("UPDATE spaces SET updated_at = ? WHERE id = ?", (now, space_id))
    return get_memory(space_id, mid)  # type: ignore[return-value]


def get_memory(space_id: str, memory_id: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM memories WHERE space_id = ? AND id = ?",
            (space_id, memory_id),
        ).fetchone()
        return _hydrate_memory_row(row) if row else None


def list_memories(
    space_id: str,
    memory_type: str | None = None,
    tag: str | None = None,
    include_superseded: bool = False,
    include_archived: bool = False,
    include_expired: bool = False,
    limit: int = 200,
) -> list[dict[str, Any]]:
    now = utc_now_iso()
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM memories WHERE space_id = ? ORDER BY updated_at DESC LIMIT ?",
            (space_id, limit),
        ).fetchall()
    items = [_hydrate_memory_row(r) for r in rows]
    if memory_type:
        items = [m for m in items if m["memory_type"] == memory_type]
    if tag:
        needle = tag.strip().lower().lstrip("#")
        items = [m for m in items if needle in m["tags"]]
    if not include_superseded:
        items = [m for m in items if not m["superseded_by"]]
    if not include_archived:
        items = [m for m in items if not m["archived"]]
    if not include_expired:
        items = [m for m in items if not m["expires_at"] or m["expires_at"] > now]
    return items


def update_memory_row(space_id: str, memory_id: str, **fields: Any) -> dict[str, Any] | None:
    existing = get_memory(space_id, memory_id)
    if not existing:
        return None
    updates: dict[str, Any] = {}
    if "fact" in fields and fields["fact"] is not None:
        updates["fact"] = str(fields["fact"]).strip()
    if "memory_type" in fields and fields["memory_type"] is not None:
        updates["memory_type"] = fields["memory_type"]
    if "tags" in fields and fields["tags"] is not None:
        updates["tags_json"] = json.dumps(normalize_tags(fields["tags"]))
    if "importance" in fields and fields["importance"] is not None:
        updates["importance"] = round(max(0.0, min(float(fields["importance"]), 1.0)), 3)
    if "source_link" in fields:
        updates["source_link"] = fields["source_link"]
    if "metadata" in fields and fields["metadata"] is not None:
        updates["metadata_json"] = json.dumps(fields["metadata"])
    if "superseded_by" in fields:
        updates["superseded_by"] = fields["superseded_by"]
    if "archived" in fields and fields["archived"] is not None:
        updates["archived"] = 1 if fields["archived"] else 0
    if "expires_at" in fields:
        updates["expires_at"] = fields["expires_at"]

    if not updates:
        return existing
    updates["updated_at"] = utc_now_iso()
    set_clause = ", ".join(f"{k} = ?" for k in updates)
    with get_conn() as conn:
        conn.execute(
            f"UPDATE memories SET {set_clause} WHERE space_id = ? AND id = ?",
            (*updates.values(), space_id, memory_id),
        )
    return get_memory(space_id, memory_id)


def delete_memory_row(space_id: str, memory_id: str) -> bool:
    with get_conn() as conn:
        cur = conn.execute(
            "DELETE FROM memories WHERE space_id = ? AND id = ?",
            (space_id, memory_id),
        )
        return cur.rowcount > 0


# ---------------------------------------------------------------------------
# Golden QA Evals & MCP State (#15 space-scoped tool permissions)
# ---------------------------------------------------------------------------

def list_eval_cases(space_id: str) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT id, space_id, question, expected_filename, created_at
            FROM eval_cases
            WHERE space_id = ?
            ORDER BY created_at ASC
            """,
            (space_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def create_eval_case(space_id: str, question: str, expected_filename: str) -> dict[str, Any]:
    case_id = uuid.uuid4().hex[:10]
    now = utc_now_iso()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO eval_cases (id, space_id, question, expected_filename, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (case_id, space_id, question.strip(), expected_filename.strip(), now),
        )
    return {
        "id": case_id,
        "space_id": space_id,
        "question": question.strip(),
        "expected_filename": expected_filename.strip(),
        "created_at": now,
    }


def delete_eval_case(space_id: str, case_id: str) -> bool:
    with get_conn() as conn:
        cur = conn.execute(
            "DELETE FROM eval_cases WHERE space_id = ? AND id = ?",
            (space_id, case_id),
        )
        return cur.rowcount > 0


def list_mcp_tools() -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT name, description, enabled, allowed_spaces_json FROM mcp_tools ORDER BY rowid ASC"
        ).fetchall()
        return [
            {
                "name": r["name"],
                "description": r["description"],
                "enabled": bool(r["enabled"]),
                "allowed_spaces": json.loads(r["allowed_spaces_json"] or "[]"),
            }
            for r in rows
        ]


def check_mcp_tool_access(name: str, space_id: str | None = None) -> tuple[bool, str | None]:
    """Return (allowed, error_reason) checking global toggle and optional space allowlist (#15)."""
    with get_conn() as conn:
        row = conn.execute(
            "SELECT enabled, allowed_spaces_json FROM mcp_tools WHERE name = ?",
            (name,),
        ).fetchone()
    if not row or not bool(row["enabled"]):
        return False, f"Tool '{name}' is disabled in Strata MCP settings."
    allowed_spaces = json.loads(row["allowed_spaces_json"] or "[]")
    if allowed_spaces and space_id and space_id not in allowed_spaces:
        return (
            False,
            f"Tool '{name}' is restricted to space(s): {', '.join(allowed_spaces)} (requested '{space_id}').",
        )
    return True, None


def is_mcp_tool_enabled(name: str) -> bool:
    ok, _ = check_mcp_tool_access(name)
    return ok


def update_mcp_tool_config(
    name: str,
    enabled: bool | None = None,
    allowed_spaces: list[str] | None = None,
) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT name, description, enabled, allowed_spaces_json FROM mcp_tools WHERE name = ?",
            (name,),
        ).fetchone()
        if not row:
            return None
        new_enabled = (1 if enabled else 0) if enabled is not None else int(row["enabled"])
        new_spaces = (
            [s.strip().lower() for s in allowed_spaces if s.strip()]
            if allowed_spaces is not None
            else json.loads(row["allowed_spaces_json"] or "[]")
        )
        conn.execute(
            "UPDATE mcp_tools SET enabled = ?, allowed_spaces_json = ? WHERE name = ?",
            (new_enabled, json.dumps(new_spaces), name),
        )
    return {
        "name": name,
        "description": row["description"],
        "enabled": bool(new_enabled),
        "allowed_spaces": new_spaces,
    }


def set_mcp_tool_enabled(name: str, enabled: bool) -> dict[str, Any] | None:
    return update_mcp_tool_config(name, enabled=enabled)


def log_mcp_call(tool: str, space_id: str | None, detail: str, latency_ms: int) -> None:
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO mcp_logs (timestamp, tool, space_id, detail, latency_ms) VALUES (?, ?, ?, ?, ?)",
            (utc_now_iso(), tool, space_id, detail, latency_ms),
        )


def list_mcp_logs(limit: int = 25) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT id, timestamp, tool, space_id, detail, latency_ms FROM mcp_logs ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]
