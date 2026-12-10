from evaluation.run_smoke_evaluation import ABSTENTION_PATTERN, _evaluate_case


def test_insufficient_evidence_indicator_recognizes_explicit_abstention():
    assert ABSTENTION_PATTERN.search("Evidence is missing. [1]")
    assert not ABSTENTION_PATTERN.search("The serial number is 12345.")


def test_retrieval_only_case_writes_context_without_calling_generator():
    record = {
        "id": "chunk-a",
        "document_id": "doc-a",
        "chunk_index": 0,
        "text": "The answer-bearing passage.",
        "score": 0.8,
        "rank": 1,
    }

    class FakeDenseRetriever:
        store = type("Store", (), {"records": [record]})()

        def retrieve(self, question, top_k):
            return [record]

    class FakeBM25Retriever:
        def search(self, question, top_k):
            return []

    case = {
        "id": "test-a",
        "stratum": "direct_factual",
        "question": "What does the passage say?",
        "expected_answers": ["The answer-bearing passage."],
        "relevance_judgment": "relevant",
        "relevance_confidence": "high",
        "relevant_document_ids": ["doc-a"],
    }

    retrieval, answer, _ = _evaluate_case(
        case,
        FakeDenseRetriever(),
        FakeBM25Retriever(),
        generator=None,
        reranker=None,
        candidate_count=10,
        top_k=1,
    )

    assert retrieval["generation_context_coverage"] is True
    assert answer["generation_status"] == "skipped"
    assert answer["generation_contexts"][0]["text"] == "The answer-bearing passage."
    assert answer["answer"] is None
