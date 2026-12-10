from __future__ import annotations

from collections import OrderedDict
from typing import Iterable

import numpy as np


def unique_document_ranking(results: Iterable[dict]) -> list[str]:
    ranked = []
    seen = set()
    for result in results:
        document_id = str(result["document_id"])
        if document_id not in seen:
            seen.add(document_id)
            ranked.append(document_id)
    return ranked


def recall_at_k(ranked_document_ids: list[str], relevant_ids: list[str], k: int) -> float:
    found = set(ranked_document_ids[:k]) & set(relevant_ids)
    return len(found) / len(set(relevant_ids)) if relevant_ids else 0.0


def precision_at_k(ranked_document_ids: list[str], relevant_ids: list[str], k: int) -> float:
    if k <= 0:
        return 0.0
    found = set(ranked_document_ids[:k]) & set(relevant_ids)
    return len(found) / k


def reciprocal_rank(ranked_document_ids: list[str], relevant_ids: list[str]) -> float:
    relevant = set(relevant_ids)
    for rank, document_id in enumerate(ranked_document_ids, start=1):
        if document_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked_document_ids: list[str], relevant_ids: list[str], k: int) -> float:
    relevant = set(relevant_ids)
    dcg = sum(
        1.0 / np.log2(rank + 1)
        for rank, document_id in enumerate(ranked_document_ids[:k], start=1)
        if document_id in relevant
    )
    ideal_count = min(len(relevant), k)
    ideal_dcg = sum(1.0 / np.log2(rank + 1) for rank in range(1, ideal_count + 1))
    return float(dcg / ideal_dcg) if ideal_dcg else 0.0


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return float(np.mean(values)) if values else 0.0
