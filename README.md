# Strata

**Project-scoped RAG workspace** with hybrid text + vector retrieval (**Qdrant + BM25 + RRF**), chunk inspection, a minimalistic React UI, and a scoped **FastMCP** server — all running via **Docker Compose**.

## Quickstart (Docker Compose)

```bash
docker compose up --build -d
```

Services started:
- **UI**: `http://localhost:3000` (Nginx serving React build + proxying `/api/*`)
- **Backend API**: `http://localhost:8000` (FastAPI + SQLite + hybrid retrieval)
- **Qdrant Vector DB**: `http://localhost:6333` (persistent volume `qdrant_data`)

### Connect an MCP Client (Antigravity / Cursor / Claude)

In **Antigravity**, add your server entry inside `"mcpServers"` in:
- **Windows**: `C:\Users\User\.gemini\config\mcp_config.json`
- **macOS / Linux**: `~/.gemini/config/mcp_config.json`

#### Option A: Remote VM over SSH (recommended for production)

Background MCP processes cannot prompt for an SSH password, so set up an SSH key once:

```powershell
# 1. Generate key on Windows (press Enter through prompts for no passphrase)
ssh-keygen -t ed25519

# 2. Copy public key to your VM (asks for password once)
type $env:USERPROFILE\.ssh\id_ed25519.pub | ssh root@YOUR_VM_IP "mkdir -p ~/.ssh && chmod 700 ~/.ssh && cat >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys"

# 3. Verify passwordless login (should print OK)
ssh -o BatchMode=yes root@YOUR_VM_IP "echo OK"
```

Then add to `mcp_config.json` (replace `YOUR_VM_IP`):

```json
{
  "mcpServers": {
    "strata-core-backend": {
      "command": "ssh",
      "args": [
        "-o",
        "BatchMode=yes",
        "root@YOUR_VM_IP",
        "docker exec -i strata-backend uv run --no-sync strata-mcp --space core-backend"
      ]
    }
  }
}
```

#### Option B: Local Docker Compose

With the stack running locally, copy the ready-made snippet from the **MCP Tools** tab in the UI, or use:

```json
{
  "mcpServers": {
    "strata-core-backend": {
      "command": "docker",
      "args": ["exec", "-i", "strata-backend", "uv", "run", "--no-sync", "strata-mcp", "--space", "core-backend"]
    }
  }
}
```

#### Option C: Local without Docker

```json
{
  "mcpServers": {
    "strata-core-backend": {
      "command": "uv",
      "args": ["--directory", "/path/to/strata-rag/backend", "run", "strata-mcp", "--space", "core-backend"]
    }
  }
}
```

To verify in Antigravity, open **Additional Options (`...`) → MCP Servers** and confirm `strata-core-backend` is connected (`list_spaces`, `search_space`, `get_document`, `ingest_note`, `delete_source`). Duplicate the entry with a different `--space <slug>` for each project.

### Environment Overrides (Optional)

Pass via `.env` or shell before `docker compose up`:

```bash
EMBEDDING_PROVIDER=ollama        # local-hash | ollama | openai
EMBEDDING_MODEL=bge-m3
EMBEDDING_DIM=1024
OLLAMA_URL=http://host.docker.internal:11434
```

### Common Commands

```bash
# View logs
docker compose logs -f

# Stop services (keeps data volumes)
docker compose down

# Stop and wipe all data
docker compose down -v
```

## Features

- **Isolated Project Spaces**: Every space gets its own Qdrant collection (`space_<slug>`), chunking settings, and scoped MCP endpoint.
- **Hybrid Retrieval (RRF)**: Combines dense cosine similarity from Qdrant with sparse BM25 lexical matching using Reciprocal Rank Fusion (`k=60`). Supports `hybrid`, `semantic`, and `bm25` modes plus `max_tokens` budgeting.
- **Structure-Aware Chunking & Deduplication**: Markdown heading-aware splitting, PDF page extraction, code-friendly chunking, and SHA-256 deduplication.
- **Minimalistic Web UI**: **Documents + Chunk Inspector**, **Retrieve Playground**, **MCP Tools + Live Logs**, and **Space Settings** with light/dark mode.
- **Scoped MCP Server (`strata-mcp`)**: Exposes `list_spaces`, `search_space`, `get_document`, `ingest_note`, and `delete_source` with live enable/disable gating from the UI.

## VM Production Deployment

Pull prebuilt GHCR images instead of building on the VM (keeps Qdrant and the backend internal, exposes only `127.0.0.1:3000`):

```bash
docker compose -f docker-compose.prod.yml pull
docker compose -f docker-compose.prod.yml up -d
```

See [`Caddyfile.example`](Caddyfile.example) for automatic HTTPS + Basic Auth via Caddy, or protect access using Tailscale / Cloudflare Tunnel.

## CI/CD (GitHub Actions)

The workflow in [`.github/workflows/docker-build.yml`](.github/workflows/docker-build.yml) automatically:
- Runs backend `pytest` on every push and pull request
- Rebuilds both `backend` and `frontend` Docker images with Buildx + GHA layer caching
- Pushes images to **GitHub Container Registry (GHCR)** on pushes to `main` and `v*.*.*` tags using the built-in `GITHUB_TOKEN`:
  - `ghcr.io/just-simon-dev/strata-rag-backend:latest`
  - `ghcr.io/just-simon-dev/strata-rag-frontend:latest`

## Local Development (Optional)

```bash
# Backend tests
cd backend && uv sync --extra dev && uv run pytest -v

# Frontend dev server
cd frontend && npm install && npm run dev
```

## Architecture

```
strata-rag/
├── docker-compose.yml       # Full stack: qdrant + backend + frontend
├── backend/
│   ├── Dockerfile
│   ├── app/
│   │   ├── main.py          # FastAPI REST API + Docker MCP config snippet
│   │   ├── mcp_server.py    # FastMCP server with --space scoping & logging
│   │   ├── retrieval.py     # Hybrid Qdrant + BM25 + RRF engine
│   │   ├── vector_store.py  # Qdrant wrapper (server or embedded local)
│   │   ├── embeddings.py    # Pluggable embeddings (local-hash / ollama / openai)
│   │   ├── chunking.py      # Structure-aware chunker & PDF/text extraction
│   │   ├── ingest.py        # Deduped ingestion, re-indexing, default seed
│   │   └── db.py            # SQLite metadata, MCP toggles & call logs
│   └── tests/test_api.py    # End-to-end API & retrieval tests
└── frontend/
    ├── Dockerfile           # Multi-stage Node 22 build -> Nginx Alpine
    └── nginx.conf           # Serves SPA and proxies /api/* -> backend:8000
```
