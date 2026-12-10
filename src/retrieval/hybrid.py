from __future__ import annotations

from typing import Any, Iterable


def reciprocal_rank_fusion(
    result_lists: Iterable[list[dict[str, Any]]],
    top_k: int,
    constant: int = 60,
) -> list[dict[str, Any]]:
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")
    if constant < 0:
        raise ValueError("constant must be non-negative")

    fused_scores: dict[str, float] = {}
    records: dict[str, dict[str, Any]] = {}
    for results in result_lists:
        for rank, result in enumerate(results, start=1):
            record_id = str(result["id"])
            records.setdefault(record_id, result)
            fused_scores[record_id] = fused_scores.get(record_id, 0.0) + 1.0 / (constant + rank)

    ranked_ids = sorted(fused_scores, key=lambda record_id: (-fused_scores[record_id], records[record_id].get("id", "")))
    return [
        {**records[record_id], "score": fused_scores[record_id], "rank": rank}
        for rank, record_id in enumerate(ranked_ids[:top_k], start=1)
    ]
