---
name: strata-rag-mcp
description: >-
  Query, retrieve, and curate knowledge across Strata RAG spaces via MCP
  (strata or strata-* servers). Trigger whenever answering questions about
  project architecture, API specs, endpoints, ADRs, runbooks, system behavior,
  domain concepts, conventions, or prior notes, as well as when creating new
  project spaces, fetching full source documents, or proactively saving/updating
  important decisions, API changes, root-cause findings, runbooks, and Markdown
  documentation in Strata.
---

# Using Strata RAG via MCP

Follow this workflow whenever interacting with a Strata MCP server (`strata` or `strata-<space>`).

## 1. Identify Server Scope & Target Space First

1. Check `<mcp_servers>` for the active Strata server name (typically `strata` when unscoped, or `strata-<slug>` when scoped). Read the lazy tool schema file (`<appDataDir>/mcp/<serverName>/<toolName>.json`) before your first `call_mcp_tool` call if you haven't loaded it yet.
2. **Unscoped vs. scoped servers**:
   - **Unscoped (`strata`, started without `--space`)**: Serves **all** spaces in Strata. Call `list_spaces` once per session to see every space's `id`, `description`, and `source_count`, then **always pass `space="<id>"` explicitly** on `search_space`, `get_document`, `ingest_note`, and `delete_source` (omitting `space` silently falls back to the first space in the database). If multiple spaces match the user's topic, search each candidate space.
   - **Scoped (`strata-<slug>`, started with `--space <slug>`)**: Locked to that single space. **Omit `space` (or pass `null`)** on tool calls — passing a different space slug or calling `create_space` raises a `PermissionError`.

## 2. Creating Project Spaces (`create_space`)

Only available on **unscoped** `strata` MCP servers (and gated by the `create_space` toggle in the UI):

1. **Always call `list_spaces` first** to verify no existing space already covers the project or domain — never create near-duplicate spaces (e.g., `strata-backend` when `core-backend` already exists).
2. Use a concise, lowercase kebab-case `name` (e.g., `strata-rag`, `payments-service`, `ml-eval`) and a clear 1-sentence `description` stating what knowledge belongs in the space so future `list_spaces` calls make routing obvious.
3. Keep default `chunk_size=512` and `chunk_overlap=64` unless the space stores unusually long reference documents or tiny snippets. Calling `create_space` on an existing slug is idempotent (`created: false`).

## 3. Two-Stage Retrieval (`search_space` → `get_document`)

Always retrieve chunks before fetching full documents to keep token usage tight.

### Stage 1 — `search_space`

- **Query phrasing**: Combine concrete identifiers (endpoint paths, function/type names, config keys) with 2–5 intent words. Avoid conversational filler.
- **Mode selection**:
  - `"hybrid"` *(default)*: Best general choice — fuses Qdrant dense ONNX embeddings (`BAAI/bge-small-en-v1.5`) + native sparse BM25 (`Qdrant/bm25`) via Reciprocal Rank Fusion.
  - `"bm25"`: Prefer for exact symbol names, error codes, CLI flags, or version strings.
  - `"semantic"`: Prefer for conceptual "how/why" questions when exact terms are unknown.
- **Quality boosters (`rerank` & `expand_context`)**:
  - Set `rerank=true` on nuanced or multi-concept queries to score top candidates with Strata's ONNX Cross-Encoder (`Xenova/ms-marco-MiniLM-L-6-v2`).
  - Set `expand_context=true` when chunks look cut off mid-thought to include `chunk_index ± 1` without fetching the entire file.
- **Context budget**: Keep `top_k` at `3`–`5` and `max_tokens` at `1200`–`1800` (default `1800`).
- **Tag filtering**: Only set `tag` after seeing available tags in prior hits; guessing a tag filters out untagged documents.
- **Retry strategy**: If `"hybrid"` returns weak hits, retry once with `rerank=true`, broader keywords, or switch `mode` (`"bm25"` vs. `"semantic"`) before concluding the space lacks the info.

### Stage 2 — `get_document` (Only When Needed)

- Call `get_document` **only** when a matched chunk references surrounding sections, tables, or code blocks not covered even with `expand_context=true`.
- Pass `source_id` from the `search_space` result (`hit.source_id`, a 12-char hex ID) and the same `space` — **never** pass `filename` or `chunk_id` as `source_id`.

## 4. Writing & Updating Knowledge (`ingest_note`)

Strata splits Markdown on `#`–`####` headings (`~512` tokens per chunk by default) and deduplicates via **SHA-256** content hashing. Structure notes so they retrieve cleanly later:

1. **Choose the right `space`**: Call `list_spaces` if unsure which space owns the note, and pass `space` explicitly (create a dedicated project space with `create_space` if none fits, or ask the user if ambiguous).
2. **Heading-per-topic**: Use a `# Title` and self-contained `## Section` headings (`150`–`400` words per section) so every chunk carries clear heading metadata and complete context.
3. **Update in place by filename**: Calling `ingest_note` with an existing `filename` in the same space **replaces** its chunks and vectors cleanly (and skips re-embedding if content is identical, returning `skipped_duplicate: true`). Prefer updating an existing note over creating fragmented duplicates.
4. **Naming & tags**:
   - Use lowercase kebab-case `.md` filenames (e.g., `auth-token-flow.md`, `adr-004-rate-limits.md`).
   - Use short, consistent lowercase `tag` values (`arch`, `api`, `adr`, `runbook`, `bugfix`, `agent-note`).
5. **Never ingest secrets**: Strip API keys, passwords, bearer tokens, private URLs with credentials, and raw `.env` values before calling `ingest_note`.

## 5. Safety & Disabled-Tool Handling

- **`delete_source` is disabled by default** in Strata's MCP settings and permanently removes both the document and its Qdrant vectors.
  - Never call `delete_source` unless the user explicitly asks to delete a specific source.
  - Pass `source_id` (resolve it via `search_space` first if the user only gave a filename) and `space`.
  - When a document is merely outdated, overwrite it with `ingest_note` using the same `filename` instead of deleting.
- **Handling `PermissionError`**:
  - `"Tool '<name>' is disabled in Strata MCP settings"` → Tell the user they can enable `<name>` in the Strata Web UI under the **MCP Tools** tab; do not attempt workarounds.
  - `"This MCP server is scoped strictly to space '<slug>'"` → Omit `space` (or use `<slug>`) or ask the user to use the unscoped `strata` MCP server.

## 6. Grounding Responses

When answering questions using Strata results, cite the `space` and `filename` (and `heading`, if present) of the chunks you relied on so the user can trace every claim back to its source.
