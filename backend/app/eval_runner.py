"""Golden QA evaluation runner computing Hit@K and MRR for a Strata space."""

from __future__ import annotations

from typing import Any

from app import db, retrieval


def run_space_eval(
    space_id: str,
    mode: retrieval.RetrievalMode = "hybrid",
    top_k: int = 3,
    rerank: bool = True,
) -> dict[str, Any]:
    space = db.get_space(space_id)
    if not space:
        raise ValueError(f"Space '{space_id}' not found")

    cases = db.list_eval_cases(space_id)
    if not cases:
        return {
            "space_id": space_id,
            "mode": mode,
            "top_k": top_k,
            "rerank": rerank,
            "total_cases": 0,
            "hit_rate": 0.0,
            "mrr": 0.0,
            "avg_latency_ms": 0,
            "results": [],
        }

    case_results: list[dict[str, Any]] = []
    hits_count = 0
    rr_sum = 0.0
    latency_sum = 0

    for case in cases:
        res = retrieval.retrieve(
            space_id=space_id,
            query=case["question"],
            mode=mode,
            top_k=top_k,
            rerank=rerank,
        )
        latency_sum += res["latency_ms"]

        # Deduplicate ranked filenames in order of first appearance
        seen_files: list[str] = []
        for hit in res["results"]:
            fname = hit.get("filename", "")
            if fname and fname not in seen_files:
                seen_files.append(fname)

        expected = case["expected_filename"].strip().lower()
        matched_rank: int | None = None
        for rank_idx, fname in enumerate(seen_files, start=1):
            if fname.strip().lower() == expected:
                matched_rank = rank_idx
                break

        rr = (1.0 / matched_rank) if matched_rank is not None else 0.0
        if matched_rank is not None:
            hits_count += 1
        rr_sum += rr

        case_results.append(
            {
                "case_id": case["id"],
                "question": case["question"],
                "expected_filename": case["expected_filename"],
                "hit": matched_rank is not None,
                "matched_rank": matched_rank,
                "reciprocal_rank": round(rr, 4),
                "top_filenames": seen_files[:top_k],
                "latency_ms": res["latency_ms"],
            }
        )

    total = len(cases)
    return {
        "space_id": space_id,
        "mode": mode,
        "top_k": top_k,
        "rerank": rerank,
        "total_cases": total,
        "hit_rate": round(hits_count / total, 4),
        "mrr": round(rr_sum / total, 4),
        "avg_latency_ms": int(round(latency_sum / total)),
        "results": case_results,
    }
