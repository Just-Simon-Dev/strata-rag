---
name: strata-rag-mcp
description: >-
  Query, retrieve, and curate project knowledge using a Strata RAG MCP server
  (e.g., strata-core-backend or any strata-* server). Use whenever searching
  project spaces, looking up architecture/API docs or notes in Strata, fetching
  full source documents from retrieval hits, or saving/updating Markdown notes
  back into a Strata knowledge space.
---

# Using Strata RAG via MCP

Follow this workflow whenever interacting with a Strata MCP server (`strata` or `strata-<space>`).

## 1. Identify Server Scope First

1. Check `<mcp_servers>` for the active Strata server name (e.g., `strata-core-backend`). Read the lazy tool schema file (`<appDataDir>/mcp/<serverName>/<toolName>.json`) before your first `call_mcp_tool` call if you haven't loaded it yet.
2. **Scoped vs. unscoped servers**:
   - Servers named `strata-<slug>` (started with `--space <slug>`) are locked to that single space. **Omit `space` (or pass `null`)** on tool calls—passing a different space slug raises a `PermissionError`.
   - If the server is unscoped (serves multiple spaces) or you are unsure which space is active, call `list_spaces` first and pass the target `space` slug explicitly on subsequent calls.

## 2. Two-Stage Retrieval (`search_space` → `get_document`)

Always retrieve chunks before fetching full documents to keep token usage tight.

### Stage 1 — `search_space`

- **Query phrasing**: Combine concrete identifiers (endpoint paths, function/type names, config keys) with 2–5 intent words. Avoid conversational filler.
- **Mode selection**:
  - `"hybrid"` *(default)*: Best general choice — fuses Qdrant dense ONNX embeddings (`BAAI/bge-small-en-v1.5`) + native sparse BM25 (`Qdrant/bm25`) via Reciprocal Rank Fusion.
  - `"bm25"`: Prefer for exact symbol names, error codes, CLI flags, or version strings.
  - `"semantic"`: Prefer for conceptual "how/why" questions when exact terms are unknown.
- **Quality boosters (`rerank` & `expand_context`)**:
  - Set `rerank: true` on nuanced or multi-concept queries to score top candidates with Strata's ONNX Cross-Encoder (`Xenova/ms-marco-MiniLM-L-6-v2`).
  - Set `expand_context: true` when you need surrounding context (`chunk_index ± 1`) without fetching an entire large file via `get_document`.
- **Context budget**: Keep `top_k` at `3`–`5` and `max_tokens` at `1200`–`1800` (default `1800`).
- **Tag filtering**: Only set `tag` after seeing available tags in prior hits; guessing a tag filters out untagged documents.
- **Retry strategy**: If `"hybrid"` returns weak hits, retry once with `rerank: true` or broader keywords / alternate `mode` before concluding the space lacks the info.

### Stage 2 — `get_document` (Only When Needed)

- Call `get_document` **only** when even `expand_context: true` isn't enough and you need the complete file.
- Pass `source_id` from the `search_space` result (`hit.source_id`, a 12-char hex ID) — **never** pass `filename` or `chunk_id`.

## 3. Writing & Updating Knowledge (`ingest_note`)

Strata splits Markdown on `#`–`####` headings (`~512` tokens per chunk by default) and deduplicates via **SHA-256** content hashing. Structure notes so they retrieve cleanly later:

1. **Heading-per-topic**: Use a `# Title` and self-contained `## Section` headings (`150`–`400` words per section) so every chunk carries clear heading metadata and complete context.
2. **Update in place by filename**: Calling `ingest_note` with an existing `filename` in the same space **replaces** its chunks and vectors cleanly (and skips re-embedding if content is identical, returning `skipped_duplicate: true`). Prefer updating an existing note over creating fragmented duplicates.
3. **Naming & tags**:
   - Use lowercase kebab-case `.md` filenames (e.g., `auth-token-flow.md`, `adr-004-rate-limits.md`).
   - Use short, consistent lowercase `tag` values (`arch`, `api`, `adr`, `runbook`, `bugfix`, `agent-note`).
4. **Never ingest secrets**: Strip API keys, passwords, bearer tokens, private URLs with credentials, and raw `.env` values before calling `ingest_note`.

## 4. Safety & Disabled-Tool Handling

- **`delete_source` is disabled by default** in Strata's MCP settings and permanently removes both the document and its Qdrant vectors.
  - Never call `delete_source` unless the user explicitly asks to delete a specific source.
  - Pass `source_id` (resolve it via `search_space` first if the user only gave a filename).
  - When a document is merely outdated, overwrite it with `ingest_note` using the same `filename` instead of deleting.
- **Handling `PermissionError`**:
  - `"Tool '<name>' is disabled in Strata MCP settings"` → Tell the user they can enable `<name>` in the Strata Web UI under the **MCP Tools** tab; do not attempt workarounds.
  - `"This MCP server is scoped strictly to space '<slug>'"` → Omit `space` (or use `<slug>`) or ask the user to add an MCP entry for the other space.

## 5. Grounding Responses

When answering questions using Strata results, cite the `filename` (and `heading`, if present) of the chunks you relied on so the user can trace every claim back to its source in the space.
