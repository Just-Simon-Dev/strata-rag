# Strata

**Project-scoped RAG workspace** with hybrid text + vector retrieval (**Qdrant + BM25 + RRF**), chunk inspection, a minimalistic React UI, and a scoped **FastMCP** server.

## Features

- **Isolated Project Spaces**: Every space gets its own Qdrant collection (`space_<slug>`), chunking parameters, and optional scoped MCP endpoint.
- **Hybrid Retrieval (RRF)**: Combines dense cosine similarity from Qdrant with sparse BM25 lexical matching using Reciprocal Rank Fusion (`k=60`). Supports `hybrid`, `semantic`, and `bm25` modes plus `max_tokens` budgeting for agents.
- **Structure-Aware Chunking & Deduplication**: Markdown heading-aware splitting, PDF page extraction, code-friendly chunking, and SHA-256 content-hash deduplication.
- **Minimalistic Web UI**: Clean sidebar + 4-tab workspace (**Documents + Chunk Inspector**, **Retrieve Playground**, **MCP Tools + Live Logs**, **Space Settings**) with light/dark mode.
- **Scoped MCP Server (`strata-mcp`)**: Exposes `list_spaces`, `search_space`, `get_document`, `ingest_note`, and `delete_source` (with live enable/disable gating from the UI and optional `--space <slug>` lock).
- **Zero-Docker Quickstart**: Uses embedded local Qdrant (`data/qdrant`) and deterministic local embeddings (`local-ngram-384`) out of the box—or switch to Docker Qdrant, Ollama, or OpenAI-compatible embeddings via env vars.

## Quickstart

### 1. Backend API

```bash
cd backend
uv sync --extra dev
uv run uvicorn app.main:app --reload --port 8000
```

### 2. Frontend UI (dev mode)

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. (Or run `npm run build` and FastAPI will serve the built UI directly on `http://localhost:8000`.)

### 3. Connect an MCP Client

Copy the ready-made snippet from the **MCP Tools** tab in the UI, or add this to your MCP config:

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

## Optional: Qdrant Server & Neural Embeddings

Start Qdrant with Docker Compose:

```bash
docker compose up -d
```

Then configure environment variables:

```bash
QDRANT_URL=http://localhost:6333
EMBEDDING_PROVIDER=ollama        # local-hash | ollama | openai
EMBEDDING_MODEL=bge-m3
EMBEDDING_DIM=1024
OLLAMA_URL=http://localhost:11434
```

## Tests

```bash
cd backend
uv run pytest
```

## Architecture

```
strata-rag/
├── backend/
│   ├── app/
│   │   ├── main.py          # FastAPI REST API + SPA static serving
│   │   ├── mcp_server.py    # FastMCP server with --space scoping & logging
│   │   ├── retrieval.py     # Hybrid Qdrant + BM25 + RRF engine
│   │   ├── vector_store.py  # Qdrant wrapper (embedded local or server)
│   │   ├── embeddings.py    # Pluggable embeddings (local-hash / ollama / openai)
│   │   ├── chunking.py      # Structure-aware chunker & PDF/text extraction
│   │   ├── ingest.py        # Deduped ingestion, re-indexing, default seed
│   │   └── db.py            # SQLite metadata, MCP toggles & call logs
│   └── tests/test_api.py    # End-to-end API & retrieval tests
├── frontend/                # Vite + React + TypeScript + Tailwind UI
└── docker-compose.yml       # Optional Qdrant server
```
