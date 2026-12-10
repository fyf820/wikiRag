from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable


CATEGORY_NAMES = (
    "A_vague_or_context_dependent",
    "B_keyword_or_entity_mismatch",
    "C_personal_or_narrative_answer",
    "D_near_miss_ranking",
    "E_noisy_or_malformed_source",
    "F_label_or_answer_quality",
)

VAGUE_PATTERNS = (
    "according to the context", "general topic", "main topic", "what was the issue",
    "what is the context", "in the context of the",
)
PERSONAL_MARKERS = (" i ", " my ", " me ", " we ", " our ", " us ")


def iter_jsonl(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def words(text: str) -> set[str]:
    return {
        word.lower() for word in re.findall(r"[A-Za-z0-9]+", text)
        if len(word) >= 4 and word.lower() not in {
            "about", "after", "according", "answer", "context", "did", "does", "from",
            "have", "that", "their", "there", "these", "they", "this", "what", "which",
            "with", "would",
        }
    }


def classify_failure(failure: dict, relevant_text: str, existing: dict | None) -> tuple[str, str, str]:
    if existing:
        return existing["category"], existing["confidence"], existing["note"]

    question = failure["question"].lower()
    answers = " ".join(failure.get("answers", []))
    normalized_source = relevant_text.lower()
    padded_source = f" {normalized_source} "

    replacement_count = relevant_text.count("\ufffd")
    has_encoding_artifacts = replacement_count > 0 or bool(re.search(r"�|[A-Za-z0-9]\?[A-Za-z0-9]", relevant_text))
    multilingual_noise = len(re.findall(r"\b(?:yang|dan|yang|untuk|dengan|yang|akan|untuk|yang)\b", normalized_source)) >= 8

    personal_marker_count = sum(padded_source.count(marker) for marker in PERSONAL_MARKERS)
    question_is_vague = any(pattern in question for pattern in VAGUE_PATTERNS)
    near_misses = failure.get("relevant_chunks_in_top_50", [])
    exact_answer = any(item["found_in_a_chunk"] for item in failure.get("answer_in_relevant_chunks", []))

    question_terms = words(failure["question"])
    answer_terms = words(answers)
    source_terms = words(relevant_text)
    lexical_overlap = len((question_terms | answer_terms) & source_terms)

    if has_encoding_artifacts or multilingual_noise:
        return "E_noisy_or_malformed_source", "high" if has_encoding_artifacts else "medium", "Relevant source text contains encoding artifacts or strong multilingual/noisy content."

    if question_is_vague or len(question_terms) <= 1:
        return "A_vague_or_context_dependent", "high", "The question is broad or depends on contextual interpretation."

    if personal_marker_count >= 20 and (len(relevant_text) >= 700 or question_is_vague):
        return "C_personal_or_narrative_answer", "medium", "The relevant evidence is heavily written in first-person or narrative prose."

    if near_misses and lexical_overlap >= 2:
        best_rank = min(item["rank"] for item in near_misses)
        return "D_near_miss_ranking", "high", f"Relevant evidence is retrievable and ranks within top 50 at rank {best_rank}; this is primarily a ranking failure."

    if near_misses and (lexical_overlap == 0 or exact_answer):
        return "D_near_miss_ranking", "medium", "Relevant evidence is present in top 50, but dense ranking placed its document outside the evaluation top 10."

    if lexical_overlap >= 2:
        return "B_keyword_or_entity_mismatch", "high", "Question or answer entities overlap with the source, suggesting a dense-vs-lexical ranking mismatch."

    if not near_misses and not exact_answer and len(relevant_text) < 300:
        return "F_label_or_answer_quality", "medium", "Relevant source is short, exact answer text is absent, and no source chunk ranks in top 50; label and source coverage need review."

    if not near_misses:
        return "B_keyword_or_entity_mismatch", "low", "The relevant source was not found in top 50; precise terms or entity coverage should be checked."

    return "D_near_miss_ranking", "medium", "Relevant chunks are present in top 50, so ranking improvement is plausible."


def main() -> None:
    parser = argparse.ArgumentParser(description="Preliminarily classify full retrieval failures")
    parser.add_argument("--analysis", required=True, type=Path)
    parser.add_argument("--index-records", required=True, type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    analysis = json.loads(args.analysis.read_text(encoding="utf-8"))
    previous_by_id: dict[str, dict] = {}
    if args.previous and args.previous.exists():
        previous = json.loads(args.previous.read_text(encoding="utf-8"))
        previous_by_id = previous.get("items", {})

    records_by_document: dict[str, list[str]] = {}
    for record in iter_jsonl(args.index_records):
        records_by_document.setdefault(str(record["document_id"]), []).append(record.get("text", ""))

    items: dict[str, dict] = {}
    for failure in analysis["failures"]:
        relevant_text = "\n".join(records_by_document.get(failure["relevant_document_id"], []))
        category, confidence, note = classify_failure(failure, relevant_text, previous_by_id.get(failure["question_id"]))
        items[failure["question_id"]] = {
            "category": category,
            "confidence": confidence,
            "note": note,
            "top50_relevant_count": len(failure.get("relevant_chunks_in_top_50", [])),
        }

    counts = Counter(item["category"] for item in items.values())
    output = {
        "categories": list(CATEGORY_NAMES),
        "classification_method": "preliminary deterministic rules plus preserved sample classifications",
        "source": str(args.analysis),
        "items": items,
        "category_counts": {category: counts[category] for category in CATEGORY_NAMES},
        "classified_count": len(items),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"classified_count": len(items), "category_counts": output["category_counts"]}, indent=2))


if __name__ == "__main__":
    main()
