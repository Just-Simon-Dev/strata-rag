# Strata

**Project-scoped RAG workspace** with ONNX neural + sparse hybrid retrieval (**Qdrant + FastEmbed + Cross-Encoder Reranker**), Golden QA evaluation, portable `.zip` space export/import, a minimalistic React UI, and a scoped **FastMCP** server — all running via **Docker Compose**.

## Quickstart (Docker Compose)

```bash
docker compose up --build -d
```

Services started:
- **UI**: `http://localhost:3000` (Nginx serving React build + proxying `/api/*`)
- **Backend API**: `http://localhost:8000` (FastAPI + SQLite + hybrid ONNX retrieval)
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

To verify in Antigravity, open **Additional Options (`...`) → MCP Servers** and confirm `strata-core-backend` (or unscoped `strata`) is connected (`list_spaces`, `create_space`, `search_space`, `get_document`, `ingest_note`, `delete_source`). Duplicate the entry with a different `--space <slug>` for each project, or omit `--space` to let agents work across all spaces.

### Environment Overrides (Optional)

By default, Strata runs ONNX models locally inside the backend container (`BAAI/bge-small-en-v1.5` + `Qdrant/bm25` + `Xenova/ms-marco-MiniLM-L-6-v2`, cached in `/data/fastembed`). Override via `.env` if desired:

```bash
EMBEDDING_PROVIDER=fastembed     # fastembed | local-hash | ollama | openai
EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
EMBEDDING_DIM=384
RERANK_PROVIDER=fastembed        # fastembed | lexical
RERANK_MODEL=Xenova/ms-marco-MiniLM-L-6-v2
OLLAMA_URL=http://host.docker.internal:11434
```

> **Upgrading existing spaces**: Click **Save & re-index** in **Space Settings** to upgrade pre-existing single-vector collections to native Qdrant dense + sparse BM25 collections with `BAAI/bge-small-en-v1.5`.

## Features

- **Native Hybrid Retrieval + Cross-Encoder Reranking**: Combines dense ONNX embeddings (`BAAI/bge-small-en-v1.5`) and Qdrant native sparse BM25 vectors (`Qdrant/bm25`) via Reciprocal Rank Fusion, with optional ONNX Cross-Encoder reranking (`Xenova/ms-marco-MiniLM-L-6-v2`) and adjacent-chunk context expansion (`±1` chunk).
- **Golden QA Evaluation Tab**: Benchmark each space with `(question → expected source)` pairs and score **Hit@K**, **MRR**, and latency across `hybrid`, `semantic`, and `bm25` modes.
- **Portable Space Export / Import (`.zip`)**: One-click export of a space's raw documents, tags, chunk settings, and Golden QA cases into a `.zip` archive, and import into an existing or brand-new space.
- **Isolated Project Spaces & Deduplication**: Per-space Qdrant collections (`space_<slug>`), Markdown heading-aware splitting, PDF page extraction, and SHA-256 deduplication.
- **Scoped MCP Server (`strata-mcp`)**: Exposes `list_spaces`, `create_space` (on unscoped servers), `search_space` (with `rerank` & `expand_context`), `get_document`, `ingest_note`, and `delete_source` with live enable/disable gating from the UI.

## VM Production Deployment & Automated CD

Pull prebuilt GHCR images on your VM (keeps Qdrant and backend internal, exposes `127.0.0.1:3000`):

```bash
docker compose -f docker-compose.prod.yml pull
docker compose -f docker-compose.prod.yml up -d
```

See [`Caddyfile.example`](Caddyfile.example) for automatic HTTPS + Basic Auth via Caddy.

### Automated VM Deploy (GitHub Actions)

[`.github/workflows/docker-build.yml`](.github/workflows/docker-build.yml) runs backend tests, builds & pushes `backend` and `frontend` images to GHCR, and automatically deploys to your VM over SSH on every push to `main` once you add these **Repository Secrets** (`Settings → Secrets and variables → Actions`):

| Secret | Required | Example |
| --- | --- | --- |
| `VM_HOST` | Yes | `45.76.123.45` |
| `VM_USER` | Yes | `root` |
| `VM_SSH_KEY` | Yes | Private SSH key (`id_ed25519`) authorized on the VM |
| `VM_PORT` | Optional | `22` (default) |
| `VM_APP_DIR` | Optional | `~/strata-rag` (default) |

If those secrets are not set yet, the `deploy-vm` job skips cleanly without failing CI.

## Local Development (Optional)

```bash
# Backend tests
cd backend && uv sync --extra dev && uv run pytest -v

# Frontend dev server
cd frontend && npm install && npm run dev
```
