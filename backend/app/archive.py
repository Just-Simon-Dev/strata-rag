"""Portable Space .zip Export and Import including documents, tags/metadata, memories, and Golden QA cases."""

from __future__ import annotations

import io
import json
import re
import zipfile
from pathlib import PurePosixPath
from typing import Any

from app import db, embeddings, ingest, vector_store

ARCHIVE_FORMAT = "strata-space-v2"
MAX_UNCOMPRESSED_BYTES = 100 * 1024 * 1024  # 100 MB safety cap
SLUG_CLEAN_RE = re.compile(r"[^a-z0-9-_]+")


def _safe_slug(raw: str) -> str:
    cleaned = SLUG_CLEAN_RE.sub("-", raw.strip().lower()).strip("-_")
    return (cleaned or "imported-space")[:62]


def export_space_zip(space_id: str) -> bytes:
    """Package a space's metadata, raw documents, atomic memories, and Golden QA cases into a .zip."""
    space = db.get_space(space_id)
    if not space:
        raise ValueError(f"Space '{space_id}' not found")

    sources = db.list_sources_with_text(space_id)
    eval_cases = db.list_eval_cases(space_id)
    memories = db.list_memories(
        space_id,
        include_superseded=True,
        include_archived=True,
        include_expired=True,
        limit=2000,
    )

    manifest_sources: list[dict[str, Any]] = []
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        used_paths: set[str] = set()
        for idx, src in enumerate(sources):
            safe_name = PurePosixPath(src["filename"].replace("\\", "/")).name or f"source-{idx}.txt"
            arc_path = f"sources/{safe_name}"
            if arc_path in used_paths:
                arc_path = f"sources/{idx}_{safe_name}"
            used_paths.add(arc_path)

            zf.writestr(arc_path, src["raw_text"].encode("utf-8"))
            manifest_sources.append(
                {
                    "archive_path": arc_path,
                    "filename": src["filename"],
                    "source_type": src["source_type"],
                    "tag": src["tag"],
                    "tags": src["tags"],
                    "metadata": src["metadata"],
                }
            )

        manifest = {
            "format": ARCHIVE_FORMAT,
            "exported_at": db.utc_now_iso(),
            "space": {
                "id": space["id"],
                "name": space["name"],
                "description": space["description"],
                "chunk_size": space["chunk_size"],
                "chunk_overlap": space["chunk_overlap"],
            },
            "sources": manifest_sources,
            "memories": memories,
            "eval_cases": [
                {
                    "question": c["question"],
                    "expected_filename": c["expected_filename"],
                }
                for c in eval_cases
            ],
        }
        zf.writestr("manifest.json", json.dumps(manifest, indent=2).encode("utf-8"))

    return buf.getvalue()


def import_space_zip(zip_bytes: bytes, target_space_id: str | None = None) -> dict[str, Any]:
    """Import a Strata space .zip (or plain Markdown/text .zip) into a new or existing space."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(zip_bytes), mode="r")
    except zipfile.BadZipFile as exc:
        raise ValueError("Invalid .zip archive") from exc

    with zf:
        total_uncompressed = sum(info.file_size for info in zf.infolist())
        if total_uncompressed > MAX_UNCOMPRESSED_BYTES:
            raise ValueError("Archive exceeds 100 MB uncompressed safety limit")

        names = set(zf.namelist())
        manifest: dict[str, Any] | None = None
        if "manifest.json" in names:
            manifest = json.loads(zf.read("manifest.json").decode("utf-8"))

        created_new = False
        if target_space_id:
            slug = _safe_slug(target_space_id)
            space = db.get_space(slug)
            if not space:
                space_meta = (manifest or {}).get("space", {})
                space = db.create_space(
                    slug=slug,
                    name=slug,
                    description=space_meta.get("description", "Imported knowledge space."),
                    embedding_model=embeddings.active_model_label(),
                    chunk_size=int(space_meta.get("chunk_size", 512)),
                    chunk_overlap=int(space_meta.get("chunk_overlap", 64)),
                )
                vector_store.ensure_collection(space["collection_name"])
                created_new = True
        else:
            space_meta = (manifest or {}).get("space", {})
            base_slug = _safe_slug(space_meta.get("id") or space_meta.get("name") or "imported-space")
            slug = base_slug
            suffix = 2
            while db.get_space(slug) is not None:
                slug = f"{base_slug[:58]}-{suffix}"
                suffix += 1
            space = db.create_space(
                slug=slug,
                name=slug,
                description=space_meta.get("description", "Imported knowledge space."),
                embedding_model=embeddings.active_model_label(),
                chunk_size=int(space_meta.get("chunk_size", 512)),
                chunk_overlap=int(space_meta.get("chunk_overlap", 64)),
            )
            vector_store.ensure_collection(space["collection_name"])
            created_new = True

        imported_sources = 0
        if manifest and isinstance(manifest.get("sources"), list):
            for entry in manifest["sources"]:
                arc_path = str(entry.get("archive_path", ""))
                if not arc_path or ".." in PurePosixPath(arc_path).parts or arc_path not in names:
                    continue
                raw_text = zf.read(arc_path).decode("utf-8", errors="replace")
                if not raw_text.strip():
                    continue
                entry_tags = entry.get("tags") or ([entry["tag"]] if entry.get("tag") else ["imported"])
                ingest.ingest_text(
                    space_id=slug,
                    filename=str(entry.get("filename") or PurePosixPath(arc_path).name),
                    text=raw_text,
                    tags=entry_tags,
                    metadata=entry.get("metadata") or {},
                    source_type=entry.get("source_type"),
                    secret_handling="off",
                )
                imported_sources += 1
        else:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                p = PurePosixPath(info.filename)
                if ".." in p.parts or p.name.startswith(".") or p.name == "manifest.json":
                    continue
                data = zf.read(info.filename)
                if not data:
                    continue
                ingest.ingest_file(space_id=slug, filename=p.name, data=data, tag="imported")
                imported_sources += 1

        imported_memories = 0
        if manifest and isinstance(manifest.get("memories"), list):
            existing_facts = {
                " ".join(m["fact"].lower().split())
                for m in db.list_memories(slug, include_superseded=True, include_archived=True, include_expired=True)
            }
            new_mems: list[dict[str, Any]] = []
            for m in manifest["memories"]:
                fact = str(m.get("fact", "")).strip()
                if not fact or " ".join(fact.lower().split()) in existing_facts:
                    continue
                created_mem = db.create_memory_row(
                    space_id=slug,
                    fact=fact,
                    memory_type=str(m.get("memory_type") or "semantic"),
                    tags=m.get("tags") or ["imported"],
                    importance=float(m.get("importance", 0.6)),
                    source_link=m.get("source_link"),
                    metadata=m.get("metadata") or {},
                    expires_at=m.get("expires_at"),
                )
                if m.get("archived"):
                    created_mem = db.update_memory_row(slug, created_mem["id"], archived=True) or created_mem
                new_mems.append(created_mem)
                existing_facts.add(" ".join(fact.lower().split()))
                imported_memories += 1

            if new_mems:
                facts_list = [x["fact"] for x in new_mems]
                dvecs = embeddings.embed_texts(facts_list)
                svecs = embeddings.sparse_embed_texts(facts_list)
                for mem_obj, dv, sv in zip(new_mems, dvecs, svecs):
                    vector_store.upsert_memory_point(slug, mem_obj, dv, sv)

        imported_evals = 0
        if manifest and isinstance(manifest.get("eval_cases"), list):
            existing_pairs = {
                (c["question"].strip().lower(), c["expected_filename"].strip().lower())
                for c in db.list_eval_cases(slug)
            }
            for item in manifest["eval_cases"]:
                q = str(item.get("question", "")).strip()
                exp = str(item.get("expected_filename", "")).strip()
                if q and exp and (q.lower(), exp.lower()) not in existing_pairs:
                    db.create_eval_case(slug, q, exp)
                    existing_pairs.add((q.lower(), exp.lower()))
                    imported_evals += 1

    return {
        "space": db.get_space(slug),
        "created_new_space": created_new,
        "imported_sources": imported_sources,
        "imported_memories": imported_memories,
        "imported_eval_cases": imported_evals,
    }
