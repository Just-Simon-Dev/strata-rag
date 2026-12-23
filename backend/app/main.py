"""FastAPI backend for Strata RAG."""

from __future__ import annotations

import re
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import archive, db, embeddings, eval_runner, ingest, retrieval, vector_store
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


app = FastAPI(title="Strata RAG API", version="0.2.0", lifespan=lifespan)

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
    source_type: str | None = None


class RetrieveRequest(BaseModel):
    query: str
    mode: Literal["hybrid", "semantic", "bm25"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=25)
    rerank: bool = False
    expand_context: bool = False
    tag: str | None = None
    source_type: str | None = None
    max_tokens: int | None = None


class CreateEvalCaseRequest(BaseModel):
    question: str
    expected_filename: str


class RunEvalRequest(BaseModel):
    mode: Literal["hybrid", "semantic", "bm25"] = "hybrid"
    top_k: int = Field(default=3, ge=1, le=15)
    rerank: bool = True


class UpdateMcpToolRequest(BaseModel):
    enabled: bool


@app.get("/api/health")
def health():
    return {
        "status": "ok",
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
    db.delete_space(space_id)
    return {"deleted": space_id}


@app.get("/api/spaces/{space_id}/sources")
def list_sources(space_id: str):
    if not db.get_space(space_id):
        raise HTTPException(status_code=404, detail="Space not found")
    return {"sources": db.list_sources(space_id)}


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
            source_type=payload.source_type,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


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


@app.delete("/api/spaces/{space_id}/sources/{source_id}")
def delete_source_endpoint(space_id: str, source_id: str):
    if not db.get_source(space_id, source_id):
        raise HTTPException(status_code=404, detail="Source not found")
    ingest.remove_source(space_id, source_id)
    return {"deleted": source_id}


@app.post("/api/spaces/{space_id}/retrieve")
def retrieve_endpoint(space_id: str, payload: RetrieveRequest):
    if not payload.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    try:
        return retrieval.retrieve(
            space_id=space_id,
            query=payload.query,
            mode=payload.mode,
            top_k=payload.top_k,
            rerank=payload.rerank,
            expand_context=payload.expand_context,
            tag=payload.tag,
            source_type=payload.source_type,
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
    updated = db.set_mcp_tool_enabled(tool_name, payload.enabled)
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
            }
        }
    }


# Serve built frontend in production if present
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
