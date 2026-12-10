import numpy as np

from evaluation.retrieval_metrics import (
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    unique_document_ranking,
)
from retrieval.bm25 import BM25
from retrieval.hybrid import reciprocal_rank_fusion
from retrieval.vector_store import VectorStore


def test_vector_store_cosine_ordering():
    store = VectorStore()
    store.add(
        [
            {"id": "a", "document_id": "doc-a", "text": "A"},
            {"id": "b", "document_id": "doc-b", "text": "B"},
            {"id": "c", "document_id": "doc-c", "text": "C"},
        ],
        np.array([[1.0, 0.0], [0.0, 1.0], [0.8, 0.2]], dtype=np.float32),
    )

    results = store.search(np.array([1.0, 0.0], dtype=np.float32), 2)

    assert results[0]["id"] == "a"
    assert [result["rank"] for result in results] == [1, 2]


def test_bm25_prefers_exact_distinctive_terms():
    bm25 = BM25([
        {"id": "a", "document_id": "doc-a", "text": "The C-17 Globemaster aircraft landed."},
        {"id": "b", "document_id": "doc-b", "text": "A military aircraft landed safely."},
    ])

    results = bm25.search("C-17 Globemaster", 2)

    assert results[0]["id"] == "a"
    assert results[0]["score"] > results[1]["score"]


def test_reciprocal_rank_fusion_combines_rankings():
    results = reciprocal_rank_fusion([
        [{"id": "a", "document_id": "doc-a"}, {"id": "b", "document_id": "doc-b"}],
        [{"id": "b", "document_id": "doc-b"}, {"id": "c", "document_id": "doc-c"}],
    ], top_k=3)

    assert results[0]["id"] == "b"
    assert [result["id"] for result in results] == ["b", "a", "c"]


def test_document_deduplication_keeps_first_document_rank():
    ranked = unique_document_ranking([
        {"document_id": "doc-a"},
        {"document_id": "doc-a"},
        {"document_id": "doc-b"},
    ])
    assert ranked == ["doc-a", "doc-b"]


def test_retrieval_metrics():
    ranked = ["doc-a", "doc-b", "doc-c"]
    assert recall_at_k(ranked, ["doc-c"], 3) == 1.0
    assert recall_at_k(ranked, ["doc-c"], 2) == 0.0
    assert precision_at_k(ranked, ["doc-c"], 3) == 1 / 3
    assert reciprocal_rank(ranked, ["doc-c"]) == 1 / 3
    assert ndcg_at_k(ranked, ["doc-c"], 3) > 0
