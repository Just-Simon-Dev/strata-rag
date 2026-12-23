"""End-to-end API, hybrid retrieval, Long-Term Memory, versioning, and zip archive tests."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient


def make_client(tmp_path: Path) -> TestClient:
    os.environ["STRATA_DATA_DIR"] = str(tmp_path)
    os.environ["STRATA_DB_PATH"] = str(tmp_path / "strata.db")
    os.environ["QDRANT_PATH"] = str(tmp_path / "qdrant")
    os.environ["QDRANT_URL"] = ""
    os.environ["EMBEDDING_PROVIDER"] = "local-hash"
    os.environ["EMBEDDING_MODEL"] = "local-ngram-384"
    os.environ["RERANK_PROVIDER"] = "lexical"

    from importlib import reload
    from app import (
        archive,
        config,
        db,
        embeddings,
        eval_runner,
        ingest,
        main,
        markdown_ops,
        mcp_server,
        memory_engine,
        retrieval,
        security,
        vector_store,
    )

    reload(config)
    reload(security)
    reload(markdown_ops)
    reload(db)
    reload(embeddings)
    vector_store._client = None
    reload(vector_store)
    reload(retrieval)
    reload(ingest)
    reload(memory_engine)
    reload(eval_runner)
    reload(archive)
    reload(mcp_server)
    reload(main)
    return TestClient(main.app)


def test_full_rag_and_long_term_memory_suite():
    with tempfile.TemporaryDirectory() as tmp:
        with make_client(Path(tmp)) as client:
            health = client.get("/api/health")
            assert health.status_code == 200
            assert health.json()["status"] == "ok"

            # 1. Create isolated space
            res = client.post(
                "/api/spaces",
                json={"name": "demo-app", "description": "Demo docs and memory"},
            )
            assert res.status_code == 201

            # 2. Server-side secret scanner (#14) rejects leaked GitHub token
            leaked_token = "ghp_" + ("A1b2C3d4E5" * 4)
            bad_note = client.post(
                "/api/spaces/demo-app/sources/text",
                json={
                    "filename": "leaked.md",
                    "text": f"Token is {leaked_token}",
                },
            )
            assert bad_note.status_code == 400

            # 3. Multi-tag + metadata note ingestion (#4, #18)
            payload = {
                "filename": "cache-policy.md",
                "tags": ["infra", "redis", "project:demo"],
                "metadata": {"source_link": "conversation://test-123"},
                "text": (
                    "# Cache Policy\n\n"
                    "## Invalidation\n"
                    "We invalidate Redis cache entries using SHA-256 content hashes "
                    "whenever a document changes.\n\n"
                    "## TTL Rules\n"
                    "Audit records retain a 24h TTL window for replay detection."
                ),
            }
            first = client.post("/api/spaces/demo-app/sources/text", json=payload)
            assert first.status_code == 201
            source_id = first.json()["source"]["id"]
            assert "redis" in first.json()["source"]["tags"]

            # 4. Partial Markdown edits (#3) + Version History & Rollback (#16)
            app_res = client.post(
                "/api/spaces/demo-app/sources/append",
                json={
                    "filename": "cache-policy.md",
                    "section": "TTL Rules",
                    "text": "Session keys use a 15-minute sliding expiration.",
                },
            )
            assert app_res.status_code == 200

            sec_res = client.post(
                "/api/spaces/demo-app/sources/section",
                json={
                    "filename": "cache-policy.md",
                    "heading": "Invalidation",
                    "content": "Updated invalidation uses pub/sub channels across nodes.",
                },
            )
            assert sec_res.status_code == 200

            versions_res = client.get(f"/api/spaces/demo-app/sources/{source_id}/versions")
            assert versions_res.status_code == 200
            versions = versions_res.json()["versions"]
            assert len(versions) == 2

            rb_res = client.post(
                f"/api/spaces/demo-app/sources/{source_id}/rollback/{versions[-1]['id']}"
            )
            assert rb_res.status_code == 200
            assert rb_res.json()["restored_version"] == 1

            # 5. Timestamps, date filter & multi-space retrieval (#5, #11)
            ret = client.post(
                "/api/spaces/demo-app/retrieve",
                json={
                    "query": "Redis SHA-256 cache invalidation",
                    "spaces": ["demo-app", "core-backend"],
                    "mode": "hybrid",
                    "top_k": 4,
                    "rerank": True,
                    "expand_context": True,
                    "since": "2020-01-01",
                },
            )
            assert ret.status_code == 200
            hits = ret.json()["results"]
            assert len(hits) >= 1
            assert hits[0]["updated_at"] is not None
            assert "redis" in hits[0]["tags"] or hits[0]["space_id"] in {"demo-app", "core-backend"}

            # 6. First-Class Atomic Memories (#6–#10, #12, #13, #18)
            m1 = client.post(
                "/api/spaces/demo-app/memories",
                json={
                    "fact": "User prefers Windows PowerShell 5.1 commands without && chaining.",
                    "memory_type": "profile",
                    "tags": ["powershell", "windows"],
                    "importance": 0.9,
                    "source_link": "conversation://conv-1",
                },
            )
            assert m1.status_code == 201
            assert m1.json()["stored"] is True
            m1_id = m1.json()["memory"]["id"]

            # Exact duplicate check (#7)
            m1_dup = client.post(
                "/api/spaces/demo-app/memories",
                json={
                    "fact": "User prefers Windows PowerShell 5.1 commands without && chaining.",
                    "memory_type": "profile",
                },
            )
            assert m1_dup.status_code == 201
            assert m1_dup.json()["status"] == "exact_duplicate"

            # Supersede with history (#8)
            sup = client.post(
                f"/api/spaces/demo-app/memories/{m1_id}/supersede",
                json={
                    "new_fact": "User runs Windows PowerShell 5.1; use semicolons and npm.cmd instead of &&.",
                },
            )
            assert sup.status_code == 200
            new_mem_id = sup.json()["memory"]["id"]
            assert sup.json()["superseded"]["superseded_by"] == new_mem_id

            # Recall (#6, #9) excludes superseded fact and ranks active replacement
            rec = client.post(
                "/api/spaces/demo-app/memories/recall",
                json={"query": "PowerShell command chaining", "top_k": 5},
            )
            assert rec.status_code == 200
            rec_ids = [r["id"] for r in rec.json()["results"]]
            assert new_mem_id in rec_ids
            assert m1_id not in rec_ids

            # Profile briefing (#10) & Consolidation (#12)
            prof = client.get("/api/spaces/demo-app/memories/profile")
            assert prof.status_code == 200
            assert prof.json()["total_active_memories"] == 1
            assert "PowerShell 5.1" in prof.json()["summary_markdown"]

            cons = client.post("/api/spaces/demo-app/memories/consolidate", json={"older_than_days": 30})
            assert cons.status_code == 200

            # 7. Space-scoped MCP tool permissions (#15)
            patch_tool = client.patch(
                "/api/mcp/tools/delete_source",
                json={"enabled": True, "allowed_spaces": ["demo-app"]},
            )
            assert patch_tool.status_code == 200
            assert patch_tool.json()["allowed_spaces"] == ["demo-app"]

            from app import db

            ok_demo, _ = db.check_mcp_tool_access("delete_source", "demo-app")
            ok_core, _ = db.check_mcp_tool_access("delete_source", "core-backend")
            assert ok_demo is True
            assert ok_core is False

            # 8. Export & Import Space .zip including memories
            exported = client.get("/api/spaces/demo-app/export")
            assert exported.status_code == 200
            imported = client.post(
                "/api/spaces/import",
                files={"file": ("strata-demo-app.zip", exported.content, "application/zip")},
            )
            assert imported.status_code == 201
            assert imported.json()["imported_sources"] == 1
            assert imported.json()["imported_memories"] >= 1
