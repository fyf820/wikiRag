from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any


class BM25:
    """A small deterministic BM25 index over chunk records."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if k1 <= 0:
            raise ValueError("k1 must be greater than zero")
        if not 0 <= b <= 1:
            raise ValueError("b must be between zero and one")

        self.records = records
        self.k1 = k1
        self.b = b
        self.tokenized = [self._tokenize(record["text"]) for record in records]
        self.document_frequencies: Counter[str] = Counter()
        self.term_frequencies: list[Counter[str]] = []

        for tokens in self.tokenized:
            frequencies = Counter(tokens)
            self.term_frequencies.append(frequencies)
            self.document_frequencies.update(frequencies.keys())

        lengths = [len(tokens) for tokens in self.tokenized]
        self.average_document_length = sum(lengths) / len(lengths) if lengths else 0.0

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"\b\w+\b", text.lower(), flags=re.UNICODE)

    def _inverse_document_frequency(self, term: str) -> float:
        document_frequency = self.document_frequencies.get(term, 0)
        document_count = len(self.records)
        return math.log(
            1 + (document_count - document_frequency + 0.5) / (document_frequency + 0.5)
        )

    def search(self, query: str, top_k: int) -> list[dict[str, Any]]:
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        if not self.records:
            return []

        query_terms = Counter(self._tokenize(query))
        scores: list[float] = []
        for index, frequencies in enumerate(self.term_frequencies):
            document_length = len(self.tokenized[index])
            length_normalization = 1 - self.b
            if self.average_document_length:
                length_normalization += self.b * document_length / self.average_document_length

            score = 0.0
            for term, query_frequency in query_terms.items():
                term_frequency = frequencies.get(term, 0)
                if not term_frequency:
                    continue
                inverse_frequency = self._inverse_document_frequency(term)
                saturation = (
                    term_frequency * (self.k1 + 1)
                    / (term_frequency + self.k1 * length_normalization)
                )
                score += inverse_frequency * saturation * query_frequency
            scores.append(score)

        count = min(top_k, len(self.records))
        indices = sorted(
            range(len(self.records)),
            key=lambda index: (-scores[index], index),
        )[:count]
        return [
            {**self.records[index], "score": scores[index], "rank": rank}
            for rank, index in enumerate(indices, start=1)
        ]
