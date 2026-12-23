"""First-class Atomic Long-Term Memory Engine (#6–#15, #17, #18)."""

from __future__ import annotations

import math
import time
from datetime import datetime, timezone
from typing import Any, Literal

from app import db, embeddings, security, vector_store

MemoryType = Literal["semantic", "episodic", "procedural", "profile"]
DuplicatePolicy = Literal["warn", "supersede", "allow"]

VALID_MEMORY_TYPES = {"semantic", "episodic", "procedural", "profile"}
RECENCY_DECAY_LAMBDA = 0.02  # ~35-day half-life on the recency bonus


def _parse_iso_days_ago(iso_str: str | None, now: datetime) -> float:
    if not iso_str:
        return 0.0
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max(0.0, (now - dt).total_seconds() / 86400.0)
    except ValueError:
        return 0.0


def _normalize_date_bound(bound: str | None, end_of_day: bool = False) -> str | None:
    if not bound or not bound.strip():
        return None
    s = bound.strip()
    if len(s) == 10 and s[4] == "-" and s[7] == "-":
        return f"{s}T23:59:59.999999+00:00" if end_of_day else f"{s}T00:00:00+00:00"
    return s


def _index_memory_vector(memory: dict[str, Any]) -> None:
    dvec = embeddings.embed_texts([memory["fact"]])[0]
    svec = embeddings.sparse_embed_texts([memory["fact"]])[0]
    vector_store.upsert_memory_point(memory["space_id"], memory, dvec, svec)


def remember(
    space_id: str,
    fact: str,
    memory_type: str = "semantic",
    tags: list[str] | None = None,
    importance: float = 0.6,
    source_link: str | None = None,
    expires_at: str | None = None,
    metadata: dict[str, Any] | None = None,
    dedup_threshold: float = 0.88,
    on_duplicate: DuplicatePolicy = "warn",
    secret_handling: str | None = None,
) -> dict[str, Any]:
    """Store an atomic memory fact with secret filtering (#14) and duplicate/conflict detection (#7)."""
    if not db.get_space(space_id):
        raise ValueError(f"Space '{space_id}' not found")

    cleaned_fact = fact.strip()
    if not cleaned_fact:
        raise ValueError("Memory fact cannot be empty")

    mtype = memory_type.strip().lower()
    if mtype not in VALID_MEMORY_TYPES:
        raise ValueError(f"Invalid memory_type '{memory_type}' (choose semantic, episodic, procedural, profile)")

    scan = security.scan_or_filter_secrets(cleaned_fact, mode=secret_handling)
    cleaned_fact = scan.cleaned_text

    # Exact text deduplication against active memories
    active_memories = db.list_memories(space_id, include_superseded=False, include_archived=False)
    norm_new = " ".join(cleaned_fact.lower().split())
    for existing in active_memories:
        if " ".join(existing["fact"].lower().split()) == norm_new:
            return {
                "status": "exact_duplicate",
                "stored": False,
                "memory": existing,
                "similar_memories": [{"memory": existing, "similarity": 1.0}],
                "redacted_secrets": scan.detected_types if scan.redacted else [],
            }

    # Semantic duplicate & conflict detection via Qdrant dense cosine similarity (#7)
    dvec = embeddings.embed_texts([cleaned_fact])[0]
    dense_candidates = vector_store.search_memory_dense(space_id, dvec, limit=6)
    active_by_id = {m["id"]: m for m in active_memories}

    similar: list[dict[str, Any]] = []
    for mid, sim in dense_candidates:
        mem = active_by_id.get(mid)
        if mem and sim >= 0.75:
            similar.append(
                {
                    "id": mem["id"],
                    "fact": mem["fact"],
                    "memory_type": mem["memory_type"],
                    "tags": mem["tags"],
                    "similarity": round(sim, 4),
                    "updated_at": mem["updated_at"],
                }
            )

    top_match = similar[0] if similar and similar[0]["similarity"] >= dedup_threshold else None
    if top_match and on_duplicate == "warn":
        return {
            "status": "potential_duplicate",
            "stored": False,
            "message": (
                "A closely matching active memory already exists. Call supersede_memory(old_id, new_fact) "
                "to replace it with history, or pass on_duplicate='supersede' / 'allow'."
            ),
            "similar_memories": similar,
            "redacted_secrets": scan.detected_types if scan.redacted else [],
        }

    supersedes_id = top_match["id"] if (top_match and on_duplicate == "supersede") else None
    created = db.create_memory_row(
        space_id=space_id,
        fact=cleaned_fact,
        memory_type=mtype,
        tags=tags,
        importance=importance,
        source_link=source_link,
        metadata=metadata,
        supersedes_id=supersedes_id,
        expires_at=_normalize_date_bound(expires_at, end_of_day=True) if expires_at else None,
    )
    svec = embeddings.sparse_embed_texts([cleaned_fact])[0]
    vector_store.upsert_memory_point(space_id, created, dvec, svec)

    if supersedes_id:
        old_updated = db.update_memory_row(space_id, supersedes_id, superseded_by=created["id"])
        if old_updated:
            _index_memory_vector(old_updated)

    return {
        "status": "superseded" if supersedes_id else "stored",
        "stored": True,
        "memory": created,
        "superseded_id": supersedes_id,
        "related_memories": similar,
        "redacted_secrets": scan.detected_types if scan.redacted else [],
    }


def recall(
    query: str,
    spaces: list[str],
    memory_types: list[str] | None = None,
    tags: list[str] | None = None,
    top_k: int = 8,
    since: str | None = None,
    until: str | None = None,
    include_superseded: bool = False,
    include_archived: bool = False,
    recency_weight: float = 0.2,
    importance_weight: float = 0.2,
) -> dict[str, Any]:
    """Retrieve memories across one or multiple spaces weighted by relevance, recency & importance (#6, #9, #11)."""
    t0 = time.perf_counter()
    now = datetime.now(timezone.utc)
    now_iso = now.isoformat()
    since_iso = _normalize_date_bound(since, end_of_day=False)
    until_iso = _normalize_date_bound(until, end_of_day=True)
    norm_tags = {t.strip().lower().lstrip("#") for t in (tags or []) if t.strip()}
    norm_types = {t.strip().lower() for t in (memory_types or []) if t.strip()}

    qvec = embeddings.embed_query(query)
    sp_q = embeddings.sparse_embed_query(query)

    w_r = max(0.0, min(float(recency_weight), 0.8))
    w_i = max(0.0, min(float(importance_weight), 0.8))

    scored_hits: list[dict[str, Any]] = []
    for sp_id in spaces:
        if not db.get_space(sp_id):
            continue
        raw_hits = vector_store.search_memory_hybrid(sp_id, qvec, sp_q, limit=max(top_k * 4, 25))
        for mid, relevance in raw_hits:
            mem = db.get_memory(sp_id, mid)
            if not mem:
                continue
            if not include_superseded and mem["superseded_by"]:
                continue
            if not include_archived and mem["archived"]:
                continue
            if mem["expires_at"] and mem["expires_at"] <= now_iso:
                continue
            if norm_types and mem["memory_type"] not in norm_types:
                continue
            if norm_tags and not (norm_tags & set(mem["tags"])):
                continue
            if since_iso and mem["updated_at"] < since_iso:
                continue
            if until_iso and mem["updated_at"] > until_iso:
                continue

            age_days = _parse_iso_days_ago(mem["updated_at"], now)
            recency_decay = math.exp(-RECENCY_DECAY_LAMBDA * age_days)
            recency_factor = (1.0 - w_r) + w_r * recency_decay
            importance_factor = (1.0 - w_i) + w_i * float(mem["importance"])
            final_score = relevance * recency_factor * importance_factor

            scored_hits.append(
                {
                    **mem,
                    "score": round(final_score, 4),
                    "raw_relevance": round(relevance, 4),
                    "age_days": round(age_days, 2),
                }
            )

    scored_hits.sort(key=lambda x: x["score"], reverse=True)
    latency_ms = int((time.perf_counter() - t0) * 1000)
    return {
        "query": query,
        "spaces": spaces,
        "latency_ms": latency_ms,
        "results": scored_hits[:top_k],
    }


def supersede_memory(
    space_id: str,
    old_memory_id: str,
    new_fact: str,
    memory_type: str | None = None,
    tags: list[str] | None = None,
    importance: float | None = None,
    source_link: str | None = None,
    expires_at: str | None = None,
    secret_handling: str | None = None,
) -> dict[str, Any]:
    """Replace an old fact while preserving full lineage history (#8)."""
    old_mem = db.get_memory(space_id, old_memory_id)
    if not old_mem:
        raise ValueError(f"Memory '{old_memory_id}' not found in space '{space_id}'")

    scan = security.scan_or_filter_secrets(new_fact.strip(), mode=secret_handling)
    created = db.create_memory_row(
        space_id=space_id,
        fact=scan.cleaned_text,
        memory_type=memory_type or old_mem["memory_type"],
        tags=tags if tags is not None else old_mem["tags"],
        importance=importance if importance is not None else old_mem["importance"],
        source_link=source_link if source_link is not None else old_mem.get("source_link"),
        metadata=old_mem.get("metadata"),
        supersedes_id=old_memory_id,
        expires_at=_normalize_date_bound(expires_at, end_of_day=True) if expires_at else old_mem.get("expires_at"),
    )
    _index_memory_vector(created)

    updated_old = db.update_memory_row(space_id, old_memory_id, superseded_by=created["id"])
    if updated_old:
        _index_memory_vector(updated_old)

    return {
        "memory": created,
        "superseded": updated_old,
        "redacted_secrets": scan.detected_types if scan.redacted else [],
    }


def update_memory(
    space_id: str,
    memory_id: str,
    fact: str | None = None,
    memory_type: str | None = None,
    tags: list[str] | None = None,
    importance: float | None = None,
    source_link: str | None = None,
    archived: bool | None = None,
    expires_at: str | None = None,
    secret_handling: str | None = None,
) -> dict[str, Any]:
    """Edit or archive/restore a memory from the Web UI (#17)."""
    existing = db.get_memory(space_id, memory_id)
    if not existing:
        raise ValueError(f"Memory '{memory_id}' not found in space '{space_id}'")

    updates: dict[str, Any] = {}
    if fact is not None:
        scan = security.scan_or_filter_secrets(fact.strip(), mode=secret_handling)
        updates["fact"] = scan.cleaned_text
    if memory_type is not None:
        if memory_type not in VALID_MEMORY_TYPES:
            raise ValueError(f"Invalid memory_type '{memory_type}'")
        updates["memory_type"] = memory_type
    if tags is not None:
        updates["tags"] = tags
    if importance is not None:
        updates["importance"] = importance
    if source_link is not None:
        updates["source_link"] = source_link or None
    if archived is not None:
        updates["archived"] = archived
    if expires_at is not None:
        updates["expires_at"] = _normalize_date_bound(expires_at, end_of_day=True) if expires_at else None

    updated = db.update_memory_row(space_id, memory_id, **updates)
    assert updated is not None
    _index_memory_vector(updated)
    return updated


def forget(space_id: str, memory_id: str, hard: bool = False) -> dict[str, Any]:
    """Archive (soft-delete by default) or permanently remove a memory (#6 & #15)."""
    existing = db.get_memory(space_id, memory_id)
    if not existing:
        raise ValueError(f"Memory '{memory_id}' not found in space '{space_id}'")

    if hard:
        vector_store.delete_chunk_vectors(vector_store.memory_collection_name(space_id), [memory_id])
        db.delete_memory_row(space_id, memory_id)
        return {"id": memory_id, "mode": "hard_deleted"}

    updated = db.update_memory_row(space_id, memory_id, archived=True)
    if updated:
        _index_memory_vector(updated)
    return {"id": memory_id, "mode": "archived", "memory": updated}


def get_profile(space_id: str, max_items: int = 20) -> dict[str, Any]:
    """Return a cheap, zero-search session briefing of core profile, procedural & high-importance facts (#10)."""
    space = db.get_space(space_id)
    if not space:
        raise ValueError(f"Space '{space_id}' not found")

    active = db.list_memories(space_id, include_superseded=False, include_archived=False, limit=300)
    profile_facts = [m for m in active if m["memory_type"] == "profile"]
    core_facts = sorted(
        [m for m in active if m["memory_type"] in {"semantic", "procedural"} and m["importance"] >= 0.7],
        key=lambda m: (m["importance"], m["updated_at"]),
        reverse=True,
    )[:max_items]
    recent_episodes = [m for m in active if m["memory_type"] == "episodic"][:5]

    lines: list[str] = [f"# Memory Profile — {space['name']}"]
    if profile_facts:
        lines.append("\n## Profile")
        lines.extend(f"- {m['fact']}" for m in profile_facts[:max_items])
    if core_facts:
        lines.append("\n## Core Knowledge & Procedures")
        lines.extend(f"- [{m['memory_type']}] {m['fact']}" for m in core_facts)
    if recent_episodes:
        lines.append("\n## Recent Episodes")
        lines.extend(f"- ({m['updated_at'][:10]}) {m['fact']}" for m in recent_episodes)

    return {
        "space_id": space_id,
        "total_active_memories": len(active),
        "profile_count": len(profile_facts),
        "core_count": len(core_facts),
        "recent_episodes_count": len(recent_episodes),
        "summary_markdown": "\n".join(lines),
        "profile_facts": profile_facts[:max_items],
        "core_facts": core_facts,
        "recent_episodes": recent_episodes,
    }


def consolidate_memories(
    space_id: str,
    older_than_days: int = 30,
    similarity_threshold: float = 0.88,
) -> dict[str, Any]:
    """On-demand memory maintenance (#12): archive expired TTL facts, merge near-duplicates, and roll up old episodes."""
    if not db.get_space(space_id):
        raise ValueError(f"Space '{space_id}' not found")

    now = datetime.now(timezone.utc)
    now_iso = now.isoformat()

    all_unarchived = db.list_memories(
        space_id,
        include_superseded=False,
        include_archived=False,
        include_expired=True,
        limit=500,
    )

    expired_archived = 0
    survivors: list[dict[str, Any]] = []
    for mem in all_unarchived:
        if mem["expires_at"] and mem["expires_at"] <= now_iso:
            upd = db.update_memory_row(space_id, mem["id"], archived=True)
            if upd:
                _index_memory_vector(upd)
            expired_archived += 1
        else:
            survivors.append(mem)

    # Deduplicate near-identical active memories (keep highest importance / newest)
    survivors.sort(key=lambda m: (m["importance"], m["updated_at"]), reverse=True)
    superseded_ids: set[str] = set()
    duplicates_merged = 0

    for mem in survivors:
        if mem["id"] in superseded_ids:
            continue
        dvec = embeddings.embed_texts([mem["fact"]])[0]
        matches = vector_store.search_memory_dense(space_id, dvec, limit=6)
        for cand_id, sim in matches:
            if cand_id == mem["id"] or cand_id in superseded_ids:
                continue
            cand = next((x for x in survivors if x["id"] == cand_id), None)
            if cand and sim >= similarity_threshold:
                upd = db.update_memory_row(space_id, cand_id, superseded_by=mem["id"])
                if upd:
                    _index_memory_vector(upd)
                superseded_ids.add(cand_id)
                duplicates_merged += 1

    # Roll up old episodic memories (>= older_than_days) grouped by YYYY-MM into a semantic digest
    old_episodes = [
        m
        for m in survivors
        if m["id"] not in superseded_ids
        and m["memory_type"] == "episodic"
        and _parse_iso_days_ago(m["updated_at"], now) >= older_than_days
    ]
    by_month: dict[str, list[dict[str, Any]]] = {}
    for ep in old_episodes:
        month_key = ep["updated_at"][:7] if len(ep["updated_at"]) >= 7 else "archive"
        by_month.setdefault(month_key, []).append(ep)

    episodes_consolidated = 0
    summaries_created = 0
    for month_key, group in by_month.items():
        if len(group) < 2:
            continue
        merged_tags: list[str] = ["consolidated", f"month:{month_key}"]
        for g in group:
            for t in g["tags"]:
                if t not in merged_tags and t != "episodic":
                    merged_tags.append(t)
        bullet_digest = f"Consolidated {month_key} episodes: " + " | ".join(
            g["fact"].rstrip(".") for g in group[:10]
        )
        summary_mem = db.create_memory_row(
            space_id=space_id,
            fact=bullet_digest,
            memory_type="semantic",
            tags=merged_tags[:10],
            importance=max(float(g["importance"]) for g in group),
            metadata={"consolidated_from": [g["id"] for g in group]},
        )
        _index_memory_vector(summary_mem)
        summaries_created += 1
        for g in group:
            upd = db.update_memory_row(space_id, g["id"], superseded_by=summary_mem["id"], archived=True)
            if upd:
                _index_memory_vector(upd)
            episodes_consolidated += 1

    return {
        "space_id": space_id,
        "expired_archived": expired_archived,
        "duplicates_merged": duplicates_merged,
        "episodes_consolidated": episodes_consolidated,
        "summaries_created": summaries_created,
    }
