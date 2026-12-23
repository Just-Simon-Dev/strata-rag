---
name: strata-rag-mcp
description: >-
  Query, retrieve, and curate project docs and long-term agent memories across
  Strata RAG spaces via MCP (strata or strata-* servers). Trigger whenever
  recalling user/project profile facts or past lessons, answering questions
  about architecture, API specs, ADRs, runbooks, or conventions, creating
  project spaces, partially updating Markdown notes, or saving atomic memories
  and knowledge in Strata.
---

# Using Strata RAG & Long-Term Memory via MCP

Follow this workflow whenever interacting with a Strata MCP server (`strata` or `strata-<space>`).

## 1. Identify Server Scope & Session Briefing

1. Check `<mcp_servers>` for the active Strata server name (`strata` when unscoped, or `strata-<slug>` when scoped). Read the lazy tool schema files (`<appDataDir>/mcp/<serverName>/<toolName>.json`) before your first `call_mcp_tool` call.
2. **Unscoped vs. scoped servers**:
   - **Unscoped (`strata`)**: Call `list_spaces` once at session start and **always pass `space="<id>"` (or `spaces=[...]`) explicitly** on subsequent calls. Only call `create_space(name, description)` after confirming no existing space fits.
   - **Scoped (`strata-<slug>`)**: Locked to `<slug>`. Omit `space` (or pass `null`) and do not call `create_space`.
3. **Fast session start (`get_profile`)**: When a space holds long-term memories (check `memory_count` in `list_spaces`), call `get_profile(space=...)` once at session start to load `profile` facts, core `procedural`/`semantic` rules, and recent episodes in a single zero-search call.

## 2. Atomic Long-Term Memory (`remember`, `recall`, `supersede_memory`, `forget`)

Prefer atomic memory records over manually merging Markdown files whenever storing discrete facts, preferences, lessons, or session events:

- **`recall(query, space=..., spaces=[...], memory_types=..., tags=..., since=..., until=...)`**:
  - Ranks facts by `relevance × recency_decay × importance` and automatically hides superseded, archived, and expired (`expires_at`) memories.
  - Pass `spaces=["memory", "<project-space>"]` to recall personal/global preferences alongside project facts in one call.
- **`remember(fact, space=..., memory_type=..., tags=[...], importance=0.6, source_link=..., expires_at=...)`**:
  - Choose `memory_type`:
    - `"profile"`: Enduring user/team identity, environment, or preferences (surfaced automatically by `get_profile`).
    - `"procedural"`: Actionable "how-to" lessons, gotchas, commands, and workflow rules.
    - `"semantic"`: Durable domain/project facts and architectural truths.
    - `"episodic"`: Time-bound session events or current work-in-progress (set `expires_at="YYYY-MM-DD"` for short-lived tasks).
  - Always attach 2–4 specific `tags` (e.g., `["lesson", "powershell", "windows"]`) and `source_link="conversation://<conversation-id>"` when available.
  - **Duplicate & conflict handling**: By default (`on_duplicate="warn"`), if a semantically close fact already exists, `remember` returns `status: "potential_duplicate"` with `similar_memories` instead of inserting a duplicate. Inspect the match and call `supersede_memory(old_memory_id, new_fact)` to update the fact while preserving history (never leave contradicting facts active).
- **`forget(memory_id, space=..., hard=False)` & `consolidate_memories(space=...)`**:
  - `forget` soft-archives (`hard=False`) by default so mistakes are reversible in the Web UI **Memories** tab.
  - Call `consolidate_memories` when asked to clean up expired facts, merge near-duplicates, and roll up 30+ day old episodes.

## 3. Document Retrieval & Partial Note Editing

Use Markdown documents for long-form specs, ADRs, API docs, and multi-section runbooks:

1. **Browse & Search (`list_documents` & `search_space`)**:
   - Call `list_documents(space=..., tag=..., updated_since=...)` to inspect files, tags, timestamps, and sizes — **never** maintain manual index notes.
   - Call `search_space(query, space=..., spaces=[...], mode="hybrid", top_k=5, rerank=True, expand_context=False, tags=[...], since=..., until=...)`. Enable `rerank=True` for nuanced queries and `expand_context=True` (`±1` chunk) before reaching for `get_document(source_id=...)`.
2. **Partial Edits First (`append_to_note` & `update_section`)**:
   - When adding a new bullet/entry or updating one heading in an existing Markdown doc, **prefer `append_to_note(filename, section, text, space=...)` or `update_section(filename, heading, content, space=...)`** over `ingest_note`. This avoids read-merge-write token overhead and prevents accidentally dropping other sections.
   - Reserve `ingest_note(filename, content, space=..., tags=[...], metadata={...})` for brand-new multi-section documents or full rewrites.
   - Every edit snapshots the previous version automatically; use `list_note_versions(source_id, space=...)` and `rollback_note(source_id, version_id, space=...)` to undo a bad write.

## 4. Safety, Secret Filtering & Citations

- **Secrets are blocked server-side**: Strata scans every `remember`, `ingest_note`, `append_to_note`, and `update_section` call for API keys, tokens, private keys, and Basic Auth URLs (`secret_handling="reject"` by default, or `"redact"` to mask as `[REDACTED:<type>]`). Strip secrets before saving.
- **Respect tool & space permissions**: Destructive tools like `delete_source` may be disabled globally or restricted to specific spaces (e.g., `allowed_spaces: ["memory"]`). If a `PermissionError` occurs, report it to the user rather than working around it.
- **Cite sources**: Always cite `space` + `filename` (and `heading`) for document hits, or memory `id` / `source_link` when answering from recalled memories.
