from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from evaluation.retrieval_metrics import (
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    unique_document_ranking,
)
from generation.answer_generator import RetrievedContext, parse_citations
from generation.local_rag import to_contexts
from generation.ollama import OllamaGenerator


ROOT = Path(__file__).resolve().parents[2]
SAMPLE_DIR = ROOT / "data" / "eval" / "samples"
MANUAL_REGRESSION_IDS = {
    "test-487",
    "test-1308",
    "test-2058",
    "test-2096",
    "test-420",
}
REFERENCE_FIELDS = {
    "answer",
    "answers",
    "expected_answer",
    "expected_answers",
    "ground_truth",
    "ground-truth",
    "prompt",
    "query",
    "question",
    "reference_answer",
    "reference_answers",
    "response",
}


def contains_reference_fields(value: object) -> bool:
    if isinstance(value, dict):
        return any(
            str(key).casefold() in REFERENCE_FIELDS or contains_reference_fields(item)
            for key, item in value.items()
        )
    if isinstance(value, list):
        return any(contains_reference_fields(item) for item in value)
    return False


def test_frozen_smoke_cases_and_relevance_labels_are_consistent():
    sample = json.loads((SAMPLE_DIR / "smoke-v1.json").read_text(encoding="utf-8"))
    labels = json.loads(
        (SAMPLE_DIR / "smoke-v1-relevance.json").read_text(encoding="utf-8")
    )

    case_ids = [case["id"] for case in sample["case_ids"]]
    label_ids = [case["question_id"] for case in labels["cases"]]

    assert len(case_ids) == sample["case_count"] == 50
    assert len(set(case_ids)) == 50
    assert set(label_ids) == set(case_ids)
    assert Counter(case["stratum"] for case in sample["case_ids"]) == sample["strata_counts"]
    assert {
        case["id"]
        for case in sample["case_ids"]
        if case["stratum"] == "manual_regression"
    } == MANUAL_REGRESSION_IDS
    assert labels["human_confirmation_required"] is True
    assert labels["second_pass_audit"]["cases_reviewed"] == 50
    assert Counter(label["judgment"] for label in labels["cases"]) == {"relevant": 50}

    for label in labels["cases"]:
        assert label["candidate_document_id"] == f"{label['question_id']}-0"
        assert label["judgment"] in {"relevant", "not_relevant", "uncertain"}
    assert next(
        label for label in labels["cases"] if label["question_id"] == "test-312"
    )["confidence"] == "medium"


def test_document_metrics_use_first_occurrence_and_expected_ranking_order():
    ranked = unique_document_ranking(
        [
            {"document_id": "doc-a", "chunk_id": "a-1"},
            {"document_id": "doc-a", "chunk_id": "a-2"},
            {"document_id": "doc-b", "chunk_id": "b-1"},
            {"document_id": "doc-c", "chunk_id": "c-1"},
        ]
    )

    assert ranked == ["doc-a", "doc-b", "doc-c"]
    assert recall_at_k(ranked, ["doc-b", "doc-c"], 2) == 0.5
    assert precision_at_k(ranked, ["doc-b", "doc-c"], 2) == 0.5
    assert reciprocal_rank(ranked, ["doc-b", "doc-c"]) == 0.5
    assert ndcg_at_k(ranked, ["doc-b", "doc-c"], 3) == pytest.approx(0.6934264)


def test_missing_retrieval_results_are_metric_misses():
    ranked: list[str] = []
    relevant = ["doc-a"]

    assert recall_at_k(ranked, relevant, 5) == 0.0
    assert precision_at_k(ranked, relevant, 5) == 0.0
    assert reciprocal_rank(ranked, relevant) == 0.0
    assert ndcg_at_k(ranked, relevant, 10) == 0.0


def test_citations_map_to_the_exact_source_and_invalid_ids_are_reported():
    contexts = [
        RetrievedContext(
            citation_id=1,
            document_id="test-487-0",
            chunk_id="test-487-0:chunk:0",
            text="The sky is blue.",
        ),
        RetrievedContext(
            citation_id=2,
            document_id="test-1308-0",
            chunk_id="test-1308-0:chunk:0",
            text="Grass is green.",
        ),
    ]

    citations, invalid_ids, answer = parse_citations(
        "The sky is blue [1]. Grass is green [2]. Unsupported [9].",
        contexts,
    )

    assert [(citation.id, citation.document_id, citation.chunk_id) for citation in citations] == [
        (1, "test-487-0", "test-487-0:chunk:0"),
        (2, "test-1308-0", "test-1308-0:chunk:0"),
    ]
    assert invalid_ids == (9,)
    assert "[9]" not in answer


def test_reference_answers_are_removed_before_generation(monkeypatch):
    reference_answer = (
        "Cane toad skin is toxic enough to kill a curious dog or cat. "
        "After handling a cane toad, wash your hands."
    )
    source_passage = (
        "Cane toad skin contains toxins that can kill pets. Wash hands after touching one."
    )
    contexts = to_contexts(
        [
            {
                "id": "test-487-0:chunk:0",
                "document_id": "test-487-0",
                "text": source_passage,
                "metadata": {
                    "question": "What is the potential danger of handling a cane toad?",
                    "answer": reference_answer,
                    "metadata": {
                        "question": "What is the potential danger of handling a cane toad?",
                        "answer": reference_answer,
                    },
                },
            }
        ]
    )
    prompts: list[str] = []
    generator = OllamaGenerator()

    def generate(prompt: str, system: str) -> tuple[str, int, int]:
        prompts.append(prompt)
        return (
            "Cane toad skin is toxic enough to kill a curious dog or cat [1].",
            0,
            0,
        )

    monkeypatch.setattr(generator, "_generate", generate)
    monkeypatch.setattr(
        generator,
        "verify_answer_claims",
        lambda answer, source_contexts, question=None: (answer, ()),
    )

    assert contexts[0].metadata is not None
    assert not contains_reference_fields(contexts[0].metadata)
    generator.generate("What is the potential danger of handling a cane toad?", contexts)

    assert len(prompts) == 1
    assert reference_answer not in prompts[0]
    assert source_passage in prompts[0]
