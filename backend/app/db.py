"""SQLite metadata store for Strata spaces, sources, chunks, evals, and MCP state."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

from app.config import SQLITE_PATH


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


DEFAULT_MCP_TOOLS = [
    ("search_space", "Hybrid semantic + BM25 retrieval inside an isolated space", 1),
    ("list_spaces", "List available project spaces and document counts", 1),
    ("create_space", "Create a new isolated project space (unscoped MCP only)", 1),
    ("get_document", "Fetch full source text or chunks by document ID", 1),
    ("ingest_note", "Allow agents to save new notes into a space", 1),
    ("delete_source", "Remove a source and its vectors (destructive)", 0),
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
                sha256 TEXT NOT NULL,
                raw_text TEXT NOT NULL,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'Indexed',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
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
                enabled INTEGER NOT NULL DEFAULT 1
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
        for name, desc, enabled in DEFAULT_MCP_TOOLS:
            conn.execute(
                "INSERT OR IGNORE INTO mcp_tools (name, description, enabled) VALUES (?, ?, ?)",
                (name, desc, enabled),
            )


def list_spaces() -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT s.*,
                   COALESCE(COUNT(DISTINCT src.id), 0) AS source_count,
                   COALESCE(SUM(src.chunk_count), 0) AS chunk_count
            FROM spaces s
            LEFT JOIN sources src ON src.space_id = s.id
            GROUP BY s.id
            ORDER BY s.created_at ASC
            """
        ).fetchall()
        return [dict(r) for r in rows]


def get_space(space_id: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT s.*,
                   COALESCE(COUNT(DISTINCT src.id), 0) AS source_count,
                   COALESCE(SUM(src.chunk_count), 0) AS chunk_count
            FROM spaces s
            LEFT JOIN sources src ON src.space_id = s.id
            WHERE s.id = ?
            GROUP BY s.id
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


def list_sources(space_id: str) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT id, space_id, filename, source_type, tag, sha256, chunk_count, status, created_at, updated_at
            FROM sources
            WHERE space_id = ?
            ORDER BY updated_at DESC
            """,
            (space_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def list_sources_with_text(space_id: str) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT id, space_id, filename, source_type, tag, sha256, raw_text, chunk_count, status, created_at, updated_at
            FROM sources
            WHERE space_id = ?
            ORDER BY filename ASC
            """,
            (space_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def get_source(space_id: str, source_id: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM sources WHERE space_id = ? AND id = ?",
            (space_id, source_id),
        ).fetchone()
        return dict(row) if row else None


def find_source_by_filename(space_id: str, filename: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM sources WHERE space_id = ? AND filename = ?",
            (space_id, filename),
        ).fetchone()
        return dict(row) if row else None


def upsert_source_and_chunks(
    space_id: str,
    filename: str,
    source_type: str,
    tag: str,
    sha256: str,
    raw_text: str,
    chunks: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]], bool]:
    """Insert or update a source and replace its chunks.

    Returns (source_dict, stored_chunks, skipped_duplicate).
    """
    existing = find_source_by_filename(space_id, filename)
    now = utc_now_iso()

    if existing and existing["sha256"] == sha256:
        stored = get_chunks_for_source(space_id, existing["id"])
        meta = {k: v for k, v in existing.items() if k != "raw_text"}
        return meta, stored, True

    source_id = existing["id"] if existing else uuid.uuid4().hex[:12]

    with get_conn() as conn:
        if existing:
            conn.execute("DELETE FROM chunks WHERE source_id = ?", (source_id,))
            conn.execute(
                """
                UPDATE sources
                SET source_type = ?, tag = ?, sha256 = ?, raw_text = ?, chunk_count = ?, status = 'Indexed', updated_at = ?
                WHERE id = ?
                """,
                (source_type, tag, sha256, raw_text, len(chunks), now, source_id),
            )
        else:
            conn.execute(
                """
                INSERT INTO sources (id, space_id, filename, source_type, tag, sha256, raw_text, chunk_count, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'Indexed', ?, ?)
                """,
                (source_id, space_id, filename, source_type, tag, sha256, raw_text, len(chunks), now, now),
            )

        stored_chunks: list[dict[str, Any]] = []
        for ch in chunks:
            chunk_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{space_id}:{source_id}:{ch['index']}"))
            meta = {
                "filename": filename,
                "source_type": source_type,
                "tag": tag,
                "heading": ch.get("heading"),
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
                    json.dumps(meta),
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
                    "metadata": meta,
                }
            )

        conn.execute("UPDATE spaces SET updated_at = ? WHERE id = ?", (now, space_id))

    source_row = get_source(space_id, source_id)
    assert source_row is not None
    source_meta = {k: v for k, v in source_row.items() if k != "raw_text"}
    return source_meta, stored_chunks, False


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
        rows = conn.execute("SELECT name, description, enabled FROM mcp_tools ORDER BY rowid ASC").fetchall()
        return [{"name": r["name"], "description": r["description"], "enabled": bool(r["enabled"])} for r in rows]


def is_mcp_tool_enabled(name: str) -> bool:
    with get_conn() as conn:
        row = conn.execute("SELECT enabled FROM mcp_tools WHERE name = ?", (name,)).fetchone()
        return bool(row["enabled"]) if row else False


def set_mcp_tool_enabled(name: str, enabled: bool) -> dict[str, Any] | None:
    with get_conn() as conn:
        conn.execute("UPDATE mcp_tools SET enabled = ? WHERE name = ?", (1 if enabled else 0, name))
        row = conn.execute("SELECT name, description, enabled FROM mcp_tools WHERE name = ?", (name,)).fetchone()
        return {"name": row["name"], "description": row["description"], "enabled": bool(row["enabled"])} if row else None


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
