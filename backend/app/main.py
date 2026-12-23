"""FastAPI backend for Strata RAG & Long-Term Memory (v0.3)."""

from __future__ import annotations

import re
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import (
    archive,
    db,
    embeddings,
    eval_runner,
    ingest,
    memory_engine,
    retrieval,
    vector_store,
)
from app.config import ROOT_DIR

SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-_]{0,62}$")


def normalize_slug(raw: str) -> str:
    slug = re.sub(r"[^a-z0-9-_]+", "-", raw.strip().lower()).strip("-_")
    if not slug or not SLUG_RE.match(slug):
        raise HTTPException(status_code=400, detail="Invalid space slug (use letters, digits, '-' or '_')")
    return slug


@asynccontextmanager
async def lifespan(_: FastAPI):
    db.init_db()
    ingest.seed_default_data()
    yield
    vector_store.close_qdrant()


app = FastAPI(title="Strata RAG API", version="0.3.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class CreateSpaceRequest(BaseModel):
    name: str
    description: str = ""
    chunk_size: int = Field(default=512, ge=128, le=2048)
    chunk_overlap: int = Field(default=64, ge=0, le=512)


class UpdateSpaceRequest(BaseModel):
    description: str | None = None
    chunk_size: int | None = Field(default=None, ge=128, le=2048)
    chunk_overlap: int | None = Field(default=None, ge=0, le=512)


class IngestTextRequest(BaseModel):
    filename: str
    text: str
    tag: str = "general"
    tags: list[str] | None = None
    metadata: dict[str, Any] | None = None
    source_type: str | None = None
    secret_handling: Literal["reject", "redact", "off"] | None = None


class AppendSectionRequest(BaseModel):
    filename: str
    section: str
    text: str
    tags: list[str] | None = None
    metadata: dict[str, Any] | None = None
    secret_handling: Literal["reject", "redact", "off"] | None = None


class UpdateSectionRequest(BaseModel):
    filename: str
    heading: str
    content: str
    tags: list[str] | None = None
    metadata: dict[str, Any] | None = None
    secret_handling: Literal["reject", "redact", "off"] | None = None


class RetrieveRequest(BaseModel):
    query: str
    spaces: list[str] | None = None
    mode: Literal["hybrid", "semantic", "bm25"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=25)
    rerank: bool = False
    expand_context: bool = False
    tag: str | None = None
    tags: list[str] | None = None
    source_type: str | None = None
    since: str | None = None
    until: str | None = None
    max_tokens: int | None = None


class RememberRequest(BaseModel):
    fact: str
    memory_type: Literal["semantic", "episodic", "procedural", "profile"] = "semantic"
    tags: list[str] | None = None
    importance: float = Field(default=0.6, ge=0.0, le=1.0)
    source_link: str | None = None
    expires_at: str | None = None
    metadata: dict[str, Any] | None = None
    on_duplicate: Literal["warn", "supersede", "allow"] = "warn"
    secret_handling: Literal["reject", "redact", "off"] | None = None


class UpdateMemoryRequest(BaseModel):
    fact: str | None = None
    memory_type: Literal["semantic", "episodic", "procedural", "profile"] | None = None
    tags: list[str] | None = None
    importance: float | None = Field(default=None, ge=0.0, le=1.0)
    source_link: str | None = None
    archived: bool | None = None
    expires_at: str | None = None


class SupersedeMemoryRequest(BaseModel):
    new_fact: str
    memory_type: Literal["semantic", "episodic", "procedural", "profile"] | None = None
    tags: list[str] | None = None
    importance: float | None = Field(default=None, ge=0.0, le=1.0)
    source_link: str | None = None
    expires_at: str | None = None


class RecallRequest(BaseModel):
    query: str
    spaces: list[str] | None = None
    memory_types: list[str] | None = None
    tags: list[str] | None = None
    top_k: int = Field(default=8, ge=1, le=50)
    since: str | None = None
    until: str | None = None
    include_superseded: bool = False
    recency_weight: float = Field(default=0.2, ge=0.0, le=0.8)
    importance_weight: float = Field(default=0.2, ge=0.0, le=0.8)


class ConsolidateRequest(BaseModel):
    older_than_days: int = Field(default=30, ge=0, le=3650)
    similarity_threshold: float = Field(default=0.88, ge=0.5, le=0.99)


class CreateEvalCaseRequest(BaseModel):
    question: str
    expected_filename: str


class RunEvalRequest(BaseModel):
    mode: Literal["hybrid", "semantic", "bm25"] = "hybrid"
    top_k: int = Field(default=3, ge=1, le=15)
    rerank: bool = True


class UpdateMcpToolRequest(BaseModel):
    enabled: bool | None = None
    allowed_spaces: list[str] | None = None


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "version": "0.3.0",
        "vector_db": vector_store.qdrant_mode_label(),
        "embedding_model": embeddings.active_model_label(),
        "reranker_model": embeddings.active_reranker_label(),
    }


@app.get("/api/spaces")
def list_spaces():
    return {"spaces": db.list_spaces()}


@app.post("/api/spaces", status_code=201)
def create_space(payload: CreateSpaceRequest):
    slug = normalize_slug(payload.name)
    if db.get_space(slug):
        raise HTTPException(status_code=409, detail=f"Space '{slug}' already exists")
    space = db.create_space(
        slug=slug,
        name=slug,
        description=payload.description.strip(),
        embedding_model=embeddings.active_model_label(),
        chunk_size=payload.chunk_size,
        chunk_overlap=payload.chunk_overlap,
    )
    vector_store.ensure_collection(space["collection_name"])
    return space


@app.post("/api/spaces/import", status_code=201)
async def import_space_endpoint(
    file: UploadFile = File(...),
    target_space: str | None = Form(None),
):
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded .zip file is empty")
    cleaned_target = normalize_slug(target_space) if target_space and target_space.strip() else None
    try:
        return archive.import_space_zip(data, target_space_id=cleaned_target)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/spaces/{space_id}/export")
def export_space_endpoint(space_id: str):
    try:
        zip_bytes = archive.export_space_zip(space_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="strata-{space_id}.zip"',
        },
    )


@app.patch("/api/spaces/{space_id}")
def update_space(space_id: str, payload: UpdateSpaceRequest):
    if not db.get_space(space_id):
        raise HTTPException(status_code=404, detail="Space not found")
    return db.update_space(
        space_id,
        description=payload.description,
        chunk_size=payload.chunk_size,
        chunk_overlap=payload.chunk_overlap,
    )


@app.delete("/api/spaces/{space_id}")
def delete_space(space_id: str):
    space = db.get_space(space_id)
    if not space:
        raise HTTPException(status_code=404, detail="Space not found")
    vector_store.delete_collection(space["collection_name"])
    vector_store.delete_collection(vector_store.memory_collection_name(space_id))
    db.delete_space(space_id)
    return {"deleted": space_id}


# ---------------------------------------------------------------------------
# Sources, Partial Markdown Edits & Version Rollback (#2, #3, #4, #14, #16)
# ---------------------------------------------------------------------------

@app.get("/api/spaces/{space_id}/sources")
def list_sources(space_id: str, tag: str | None = None, updated_since: str | None = None):
    if not db.get_space(space_id):
        raise HTTPException(status_code=404, detail="Space not found")
    return {"sources": db.list_sources(space_id, tag=tag, updated_since=updated_since)}


@app.post("/api/spaces/{space_id}/sources/text", status_code=201)
def ingest_text_endpoint(space_id: str, payload: IngestTextRequest):
    if not payload.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    try:
        return ingest.ingest_text(
            space_id=space_id,
            filename=payload.filename.strip() or "note.md",
            text=payload.text,
            tag=payload.tag,
            tags=payload.tags,
            metadata=payload.metadata,
            source_type=payload.source_type,
            secret_handling=payload.secret_handling,
        )
    except ValueError as exc:
        status = 400 if "Secret/credential" in str(exc) else 404
        raise HTTPException(status_code=status, detail=str(exc)) from exc


@app.post("/api/spaces/{space_id}/sources/append")
def append_section_endpoint(space_id: str, payload: AppendSectionRequest):
    if not payload.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    try:
        return ingest.append_to_note(
            space_id=space_id,
            filename=payload.filename.strip(),
            section=payload.section.strip(),
            text=payload.text,
            tags=payload.tags,
            metadata=payload.metadata,
            secret_handling=payload.secret_handling,
        )
    except ValueError as exc:
        status = 400 if "Secret/credential" in str(exc) else 404
        raise HTTPException(status_code=status, detail=str(exc)) from exc


@app.post("/api/spaces/{space_id}/sources/section")
def update_section_endpoint(space_id: str, payload: UpdateSectionRequest):
    try:
        return ingest.update_note_section(
            space_id=space_id,
            filename=payload.filename.strip(),
            heading=payload.heading.strip(),
            content=payload.content,
            tags=payload.tags,
            metadata=payload.metadata,
            secret_handling=payload.secret_handling,
        )
    except ValueError as exc:
        status = 400 if "Secret/credential" in str(exc) else 404
        raise HTTPException(status_code=status, detail=str(exc)) from exc


@app.post("/api/spaces/{space_id}/sources/upload", status_code=201)
async def upload_source_endpoint(
    space_id: str,
    file: UploadFile = File(...),
    tag: str = Form("general"),
):
    if not db.get_space(space_id):
        raise HTTPException(status_code=404, detail="Space not found")
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    filename = file.filename or "upload.txt"
    return ingest.ingest_file(space_id=space_id, filename=filename, data=data, tag=tag)


@app.get("/api/spaces/{space_id}/sources/{source_id}/chunks")
def get_source_chunks(space_id: str, source_id: str):
    if not db.get_source(space_id, source_id):
        raise HTTPException(status_code=404, detail="Source not found")
    return {"chunks": db.get_chunks_for_source(space_id, source_id)}


@app.get("/api/spaces/{space_id}/sources/{source_id}/versions")
def list_source_versions_endpoint(space_id: str, source_id: str):
    if not db.get_source(space_id, source_id):
        raise HTTPException(status_code=404, detail="Source not found")
    return {"versions": db.list_source_versions(space_id, source_id)}


@app.post("/api/spaces/{space_id}/sources/{source_id}/rollback/{version_id}")
def rollback_source_endpoint(space_id: str, source_id: str, version_id: str):
    try:
        return ingest.rollback_source_to_version(space_id, source_id, version_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.delete("/api/spaces/{space_id}/sources/{source_id}")
def delete_source_endpoint(space_id: str, source_id: str):
    if not db.get_source(space_id, source_id):
        raise HTTPException(status_code=404, detail="Source not found")
    ingest.remove_source(space_id, source_id)
    return {"deleted": source_id}


# ---------------------------------------------------------------------------
# Retrieval (#5, #11)
# ---------------------------------------------------------------------------

@app.post("/api/spaces/{space_id}/retrieve")
def retrieve_endpoint(space_id: str, payload: RetrieveRequest):
    if not payload.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    target_spaces = payload.spaces if payload.spaces else [space_id]
    try:
        return retrieval.retrieve_multi(
            spaces=target_spaces,
            query=payload.query,
            mode=payload.mode,
            top_k=payload.top_k,
            rerank=payload.rerank,
            expand_context=payload.expand_context,
            tag=payload.tag,
            tags=payload.tags,
            source_type=payload.source_type,
            since=payload.since,
            until=payload.until,
            max_tokens=payload.max_tokens,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/spaces/{space_id}/reindex")
def reindex_endpoint(space_id: str):
    try:
        return ingest.reindex_space(space_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Atomic Long-Term Memories (#6–#10, #12–#15, #17, #18)
# ---------------------------------------------------------------------------

@app.get("/api/spaces/{space_id}/memories")
def list_memories_endpoint(
    space_id: str,
    memory_type: str | None = None,
    tag: str | None = None,
    include_superseded: bool = False,
    include_archived: bool = False,
):
    if not db.get_space(space_id):
        raise HTTPException(status_code=404, detail="Space not found")
    return {
        "memories": db.list_memories(
            space_id=space_id,
            memory_type=memory_type,
            tag=tag,
            include_superseded=include_superseded,
            include_archived=include_archived,
        )
    }


@app.get("/api/spaces/{space_id}/memories/profile")
def get_profile_endpoint(space_id: str):
    try:
        return memory_engine.get_profile(space_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/spaces/{space_id}/memories", status_code=201)
def remember_endpoint(space_id: str, payload: RememberRequest):
    try:
        return memory_engine.remember(
            space_id=space_id,
            fact=payload.fact,
            memory_type=payload.memory_type,
            tags=payload.tags,
            importance=payload.importance,
            source_link=payload.source_link,
            expires_at=payload.expires_at,
            metadata=payload.metadata,
            on_duplicate=payload.on_duplicate,
            secret_handling=payload.secret_handling,
        )
    except ValueError as exc:
        status = 400 if ("Secret/credential" in str(exc) or "Invalid" in str(exc) or "empty" in str(exc)) else 404
        raise HTTPException(status_code=status, detail=str(exc)) from exc


@app.post("/api/spaces/{space_id}/memories/recall")
def recall_endpoint(space_id: str, payload: RecallRequest):
    if not payload.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    targets = payload.spaces if payload.spaces else [space_id]
    return memory_engine.recall(
        query=payload.query,
        spaces=targets,
        memory_types=payload.memory_types,
        tags=payload.tags,
        top_k=payload.top_k,
        since=payload.since,
        until=payload.until,
        include_superseded=payload.include_superseded,
        recency_weight=payload.recency_weight,
        importance_weight=payload.importance_weight,
    )


@app.patch("/api/spaces/{space_id}/memories/{memory_id}")
def update_memory_endpoint(space_id: str, memory_id: str, payload: UpdateMemoryRequest):
    try:
        return memory_engine.update_memory(
            space_id=space_id,
            memory_id=memory_id,
            fact=payload.fact,
            memory_type=payload.memory_type,
            tags=payload.tags,
            importance=payload.importance,
            source_link=payload.source_link,
            archived=payload.archived,
            expires_at=payload.expires_at,
        )
    except ValueError as exc:
        status = 400 if "Secret/credential" in str(exc) else 404
        raise HTTPException(status_code=status, detail=str(exc)) from exc


@app.post("/api/spaces/{space_id}/memories/{memory_id}/supersede")
def supersede_memory_endpoint(space_id: str, memory_id: str, payload: SupersedeMemoryRequest):
    try:
        return memory_engine.supersede_memory(
            space_id=space_id,
            old_memory_id=memory_id,
            new_fact=payload.new_fact,
            memory_type=payload.memory_type,
            tags=payload.tags,
            importance=payload.importance,
            source_link=payload.source_link,
            expires_at=payload.expires_at,
        )
    except ValueError as exc:
        status = 400 if "Secret/credential" in str(exc) else 404
        raise HTTPException(status_code=status, detail=str(exc)) from exc


@app.delete("/api/spaces/{space_id}/memories/{memory_id}")
def forget_memory_endpoint(space_id: str, memory_id: str, hard: bool = False):
    try:
        return memory_engine.forget(space_id=space_id, memory_id=memory_id, hard=hard)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/spaces/{space_id}/memories/consolidate")
def consolidate_memories_endpoint(space_id: str, payload: ConsolidateRequest):
    try:
        return memory_engine.consolidate_memories(
            space_id=space_id,
            older_than_days=payload.older_than_days,
            similarity_threshold=payload.similarity_threshold,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Golden QA Evaluation & MCP Config
# ---------------------------------------------------------------------------

@app.get("/api/spaces/{space_id}/eval/cases")
def list_eval_cases_endpoint(space_id: str):
    if not db.get_space(space_id):
        raise HTTPException(status_code=404, detail="Space not found")
    return {"cases": db.list_eval_cases(space_id)}


@app.post("/api/spaces/{space_id}/eval/cases", status_code=201)
def create_eval_case_endpoint(space_id: str, payload: CreateEvalCaseRequest):
    if not db.get_space(space_id):
        raise HTTPException(status_code=404, detail="Space not found")
    if not payload.question.strip() or not payload.expected_filename.strip():
        raise HTTPException(status_code=400, detail="Question and expected filename are required")
    return db.create_eval_case(space_id, payload.question, payload.expected_filename)


@app.delete("/api/spaces/{space_id}/eval/cases/{case_id}")
def delete_eval_case_endpoint(space_id: str, case_id: str):
    if not db.delete_eval_case(space_id, case_id):
        raise HTTPException(status_code=404, detail="Evaluation case not found")
    return {"deleted": case_id}


@app.post("/api/spaces/{space_id}/eval/run")
def run_eval_endpoint(space_id: str, payload: RunEvalRequest):
    try:
        return eval_runner.run_space_eval(
            space_id=space_id,
            mode=payload.mode,
            top_k=payload.top_k,
            rerank=payload.rerank,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/mcp/tools")
def get_mcp_tools():
    return {"tools": db.list_mcp_tools()}


@app.patch("/api/mcp/tools/{tool_name}")
def update_mcp_tool(tool_name: str, payload: UpdateMcpToolRequest):
    updated = db.update_mcp_tool_config(
        tool_name,
        enabled=payload.enabled,
        allowed_spaces=payload.allowed_spaces,
    )
    if not updated:
        raise HTTPException(status_code=404, detail="MCP tool not found")
    return updated


@app.get("/api/mcp/logs")
def get_mcp_logs(limit: int = 25):
    return {"logs": db.list_mcp_logs(limit=limit)}


@app.get("/api/spaces/{space_id}/mcp-config")
def get_mcp_config(space_id: str):
    if not db.get_space(space_id):
        raise HTTPException(status_code=404, detail="Space not found")
    return {
        "mcpServers": {
            "strata": {
                "command": "docker",
                "args": [
                    "exec",
                    "-i",
                    "strata-backend",
                    "uv",
                    "run",
                    "--no-sync",
                    "strata-mcp",
                ],
            },
            f"strata-{space_id}": {
                "command": "docker",
                "args": [
                    "exec",
                    "-i",
                    "strata-backend",
                    "uv",
                    "run",
                    "--no-sync",
                    "strata-mcp",
                    "--space",
                    space_id,
                ],
            },
        }
    }


FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"
if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(FRONTEND_DIST / "index.html"))
