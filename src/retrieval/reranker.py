from __future__ import annotations

from typing import Any, Protocol, Sequence


class CrossEncoderModel(Protocol):
    def predict(
        self,
        sentences: list[tuple[str, str]],
        batch_size: int,
        show_progress_bar: bool,
    ) -> Sequence[float]:
        ...


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str,
        *,
        model: CrossEncoderModel | None = None,
        batch_size: int = 32,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero.")
        if model is None:
            from sentence_transformers import CrossEncoder

            model = CrossEncoder(model_name)
        self.model_name = model_name
        self.model = model
        self.batch_size = batch_size

    def rerank(
        self,
        question: str,
        candidates: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        if not question.strip():
            raise ValueError("question cannot be empty.")
        if not candidates:
            return []

        scores = self.model.predict(
            [(question, str(candidate["text"])) for candidate in candidates],
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        if len(scores) != len(candidates):
            raise RuntimeError(
                "Cross-encoder returned a different number of scores than candidates."
            )

        ranked = sorted(
            zip(candidates, scores),
            key=lambda item: (-float(item[1]), str(item[0]["id"])),
        )
        return [
            {
                **candidate,
                "fusion_score": candidate.get("score"),
                "score": float(score),
                "reranker_score": float(score),
                "rank": rank,
            }
            for rank, (candidate, score) in enumerate(ranked, start=1)
        ]
