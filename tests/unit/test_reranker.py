import pytest

from retrieval.reranker import CrossEncoderReranker


class FakeCrossEncoder:
    def __init__(self, scores):
        self.scores = scores
        self.pairs = None

    def predict(self, sentences, batch_size, show_progress_bar):
        self.pairs = sentences
        return self.scores


def test_reranker_orders_candidates_and_keeps_fusion_scores():
    model = FakeCrossEncoder([0.1, 0.9, 0.9])
    reranker = CrossEncoderReranker("fake-model", model=model)
    candidates = [
        {"id": "chunk-b", "text": "B", "score": 0.2},
        {"id": "chunk-c", "text": "C", "score": 0.3},
        {"id": "chunk-a", "text": "A", "score": 0.4},
    ]

    results = reranker.rerank("question", candidates)

    assert [result["id"] for result in results] == ["chunk-a", "chunk-c", "chunk-b"]
    assert [result["rank"] for result in results] == [1, 2, 3]
    assert results[0]["fusion_score"] == 0.4
    assert results[0]["reranker_score"] == 0.9
    assert model.pairs == [("question", "B"), ("question", "C"), ("question", "A")]


def test_reranker_rejects_mismatched_score_count():
    reranker = CrossEncoderReranker("fake-model", model=FakeCrossEncoder([0.5]))

    with pytest.raises(RuntimeError, match="different number of scores"):
        reranker.rerank(
            "question",
            [
                {"id": "chunk-a", "text": "A"},
                {"id": "chunk-b", "text": "B"},
            ],
        )


def test_reranker_rejects_empty_question():
    reranker = CrossEncoderReranker("fake-model", model=FakeCrossEncoder([]))

    with pytest.raises(ValueError, match="question cannot be empty"):
        reranker.rerank("  ", [])
