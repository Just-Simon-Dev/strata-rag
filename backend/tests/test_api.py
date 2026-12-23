"""API, hybrid retrieval, Golden QA evaluation, and Space zip export/import tests."""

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
    # Use deterministic offline local-hash provider so CI unit tests run in ~1s without downloads
    os.environ["EMBEDDING_PROVIDER"] = "local-hash"
    os.environ["EMBEDDING_MODEL"] = "local-ngram-384"
    os.environ["RERANK_PROVIDER"] = "lexical"

    from importlib import reload
    from app import archive, config, db, embeddings, eval_runner, ingest, main, retrieval, vector_store

    reload(config)
    reload(db)
    reload(embeddings)
    vector_store._client = None
    reload(vector_store)
    reload(retrieval)
    reload(ingest)
    reload(eval_runner)
    reload(archive)
    reload(main)
    return TestClient(main.app)


def test_space_ingest_retrieve_eval_and_archive():
    with tempfile.TemporaryDirectory() as tmp:
        with make_client(Path(tmp)) as client:
            health = client.get("/api/health")
            assert health.status_code == 200
            assert health.json()["status"] == "ok"

            # Create an isolated space
            res = client.post(
                "/api/spaces",
                json={"name": "demo-app", "description": "Demo docs"},
            )
            assert res.status_code == 201
            assert res.json()["id"] == "demo-app"

            # Ingest multi-section Markdown note
            payload = {
                "filename": "cache-policy.md",
                "tag": "infra",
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
            assert first.json()["skipped_duplicate"] is False
            source_id = first.json()["source"]["id"]

            # Re-ingest exact same content -> deduplicated
            second = client.post("/api/spaces/demo-app/sources/text", json=payload)
            assert second.status_code == 201
            assert second.json()["skipped_duplicate"] is True

            # Chunk inspector
            chunks = client.get(f"/api/spaces/demo-app/sources/{source_id}/chunks")
            assert chunks.status_code == 200
            assert len(chunks.json()["chunks"]) >= 2

            # Hybrid, semantic, and BM25 retrieval with rerank + expand_context
            for mode in ("hybrid", "semantic", "bm25"):
                ret = client.post(
                    "/api/spaces/demo-app/retrieve",
                    json={
                        "query": "Redis SHA-256 cache invalidation",
                        "mode": mode,
                        "top_k": 3,
                        "rerank": True,
                        "expand_context": True,
                    },
                )
                assert ret.status_code == 200
                body = ret.json()
                assert body["reranked"] is True
                assert body["context_expanded"] is True
                hits = body["results"]
                assert len(hits) >= 1
                assert hits[0]["filename"] == "cache-policy.md"

            # Golden QA Evaluation
            ev_case = client.post(
                "/api/spaces/demo-app/eval/cases",
                json={
                    "question": "How are Redis cache entries invalidated?",
                    "expected_filename": "cache-policy.md",
                },
            )
            assert ev_case.status_code == 201

            ev_run = client.post(
                "/api/spaces/demo-app/eval/run",
                json={"mode": "hybrid", "top_k": 3, "rerank": True},
            )
            assert ev_run.status_code == 200
            ev_data = ev_run.json()
            assert ev_data["total_cases"] == 1
            assert ev_data["hit_rate"] == 1.0
            assert ev_data["mrr"] == 1.0

            # Export Space as .zip and re-import as a new cloned space
            exported = client.get("/api/spaces/demo-app/export")
            assert exported.status_code == 200
            assert exported.headers["content-type"] == "application/zip"

            imported = client.post(
                "/api/spaces/import",
                files={"file": ("strata-demo-app.zip", exported.content, "application/zip")},
            )
            assert imported.status_code == 201
            imp_body = imported.json()
            assert imp_body["created_new_space"] is True
            assert imp_body["imported_sources"] == 1
            assert imp_body["imported_eval_cases"] == 1

            # MCP tool toggle & create_space tool check
            tools_res = client.get("/api/mcp/tools")
            assert tools_res.status_code == 200
            tool_names = {t["name"] for t in tools_res.json()["tools"]}
            assert "create_space" in tool_names

            from app import mcp_server

            created_mcp = mcp_server.create_space.fn(
                name="agent-created-space",
                description="Created by MCP agent",
            ) if hasattr(mcp_server.create_space, "fn") else mcp_server.create_space(
                name="agent-created-space",
                description="Created by MCP agent",
            )
            assert created_mcp["created"] is True
            assert created_mcp["space"]["id"] == "agent-created-space"

            toggle = client.patch("/api/mcp/tools/delete_source", json={"enabled": True})
            assert toggle.status_code == 200
            assert toggle.json()["enabled"] is True

            deleted = client.delete(f"/api/spaces/demo-app/sources/{source_id}")
            assert deleted.status_code == 200
