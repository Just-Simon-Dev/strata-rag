"""API and hybrid retrieval tests for Strata RAG."""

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

    # Import after env vars are set
    from importlib import reload
    from app import config, db, main, vector_store

    reload(config)
    reload(db)
    vector_store._client = None
    reload(vector_store)
    reload(main)
    return TestClient(main.app)


def test_space_ingest_retrieve_and_dedup():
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

            # Ingest Markdown note
            payload = {
                "filename": "cache-policy.md",
                "tag": "infra",
                "text": (
                    "# Cache Policy\n\n"
                    "We invalidate Redis cache entries using SHA-256 content hashes "
                    "whenever a document changes."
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
            assert len(chunks.json()["chunks"]) >= 1

            # Hybrid, semantic, and BM25 retrieval
            for mode in ("hybrid", "semantic", "bm25"):
                ret = client.post(
                    "/api/spaces/demo-app/retrieve",
                    json={"query": "Redis SHA-256 cache invalidation", "mode": mode, "top_k": 3},
                )
                assert ret.status_code == 200
                hits = ret.json()["results"]
                assert len(hits) >= 1
                assert hits[0]["filename"] == "cache-policy.md"

            # MCP tool toggle
            toggle = client.patch("/api/mcp/tools/delete_source", json={"enabled": True})
            assert toggle.status_code == 200
            assert toggle.json()["enabled"] is True

            # Delete source
            deleted = client.delete(f"/api/spaces/demo-app/sources/{source_id}")
            assert deleted.status_code == 200
