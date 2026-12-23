# Strata

**Project-scoped RAG & Long-Term Agent Memory workspace** with ONNX neural + sparse hybrid retrieval (**Qdrant + FastEmbed + Cross-Encoder Reranker**), atomic memory management (`remember` / `recall` / `supersede` / `get_profile`), partial Markdown editing with version rollback, Golden QA evaluation, portable `.zip` space export/import, a minimalistic React UI, and a **FastMCP** server — all running via **Docker Compose**.

## Quickstart (Docker Compose)

```bash
docker compose up --build -d
```

Services started:
- **UI**: `http://localhost:3000` (Nginx serving React build + proxying `/api/*`)
- **Backend API**: `http://localhost:8000` (FastAPI + SQLite + hybrid ONNX retrieval + Memory Engine)
- **Qdrant Vector DB**: `http://localhost:6333` (persistent volume `qdrant_data`)

## Features

### 1. First-Class Long-Term Memory Engine
- **Atomic Memory Records (`remember`, `recall`, `forget`)**: Store discrete `profile`, `semantic`, `procedural`, and `episodic` facts in per-space Qdrant hybrid collections (`mem_<slug>`).
- **Duplicate & Conflict Detection + History (`supersede_memory`)**: Automatically detects semantically close active facts on `remember` and lets agents or users supersede outdated facts while keeping full lineage (`supersedes_id` ↔ `superseded_by`).
- **Recency × Importance Ranking**: `recall` weights hybrid relevance by exponential recency decay and fact importance (`0.0`–`1.0`), while hiding superseded, archived, and expired (`expires_at`) facts.
- **Instant Session Briefing (`get_profile`)**: One zero-search call returns active `profile` facts, core `procedural`/`semantic` rules, and recent episodes.
- **On-Demand Consolidation (`consolidate_memories`)**: Archives expired TTL facts, merges near-duplicates, and rolls up 30+ day old episodes into monthly summaries (manual/MCP trigger, no background cron).
- **Dedicated Web UI "Memories" Tab**: Browse, filter, preview `get_profile()`, create, edit, supersede, archive/restore, and consolidate memories visually, complete with `conversation://...` provenance links.

### 2. Document RAG, Partial Edits & Safety
- **Native Hybrid Retrieval + Cross-Encoder Reranking**: Combines dense ONNX embeddings (`BAAI/bge-small-en-v1.5`) and Qdrant native sparse BM25 (`Qdrant/bm25`) via RRF, with `Xenova/ms-marco-MiniLM-L-6-v2` reranking and `±1` chunk context expansion.
- **Multi-Space & Temporal Search**: Query multiple spaces at once (`spaces=["memory", "core-backend"]`) with multi-tag arrays (`tags: list[str]`), custom `metadata`, timestamps on every hit, and `since` / `until` date filters.
- **Partial Markdown Updates & Version Rollback**: `list_documents`, `append_to_note`, and `update_section` eliminate read-merge-write loops; every edit snapshots prior versions automatically with one-click rollback (`list_note_versions`, `rollback_note`, and the UI **History** inspector).
- **Server-Side Secret Scanner & Space-Scoped Permissions**: Rejects or redacts leaked API keys/tokens (`ghp_`, `sk-`, `AKIA`, `AIza`, JWTs, private keys) on save, and lets you restrict destructive MCP tools (like `delete_source`) to specific spaces (`Allowed spaces` in **MCP Tools**).
- **Built-In MCP Instructions, Golden QA Eval & `.zip` Portability**: FastMCP ships built-in recall/save guidance to connected clients; benchmark retrieval with **Hit@K** & **MRR**; export/import entire spaces (docs + memories + evals) as `.zip`.

## Connect an MCP Client (Antigravity / Cursor / Claude)

In **Antigravity**, add your server entry inside `"mcpServers"` in:
- **Windows**: `C:\Users\User\.gemini\config\mcp_config.json`
- **macOS / Linux**: `~/.gemini/config/mcp_config.json`

### Option A: Remote VM over SSH (unscoped across all spaces — recommended)

```json
{
  "mcpServers": {
    "strata": {
      "command": "ssh",
      "args": [
        "-o",
        "BatchMode=yes",
        "root@YOUR_VM_IP",
        "docker exec -i strata-backend uv run --no-sync strata-mcp"
      ]
    }
  }
}
```

*(Append `--space <slug>` if you want to lock an MCP entry strictly to a single project space.)*

### Option B: Local Docker Compose

```json
{
  "mcpServers": {
    "strata": {
      "command": "docker",
      "args": ["exec", "-i", "strata-backend", "uv", "run", "--no-sync", "strata-mcp"]
    }
  }
}
```

## VM Production Deployment & Automated CD

```bash
docker compose -f docker-compose.prod.yml pull
docker compose -f docker-compose.prod.yml up -d
```

See [`Caddyfile.example`](Caddyfile.example) for automatic HTTPS + Basic Auth via Caddy. Add `VM_HOST`, `VM_USER`, and `VM_SSH_KEY` (plus optional `VM_PORT` / `VM_APP_DIR`) in GitHub Actions Secrets to auto-deploy on every push to `main`.
