"""Regenerate the 50-case gate answers with the PR's answer-generation code.

The golden set's frozen contexts are reused, so this exercises the PR's prompt,
citation, verification, and Ollama generation code without requiring a separate
search index in CI. Retrieval itself is still frozen: this is an
answer-generation regression gate, not a retrieval regression gate.

Usage:
    python -m evals.regenerate_gate_answers \
        --golden evals/golden_set.jsonl \
        --output evals/candidate_answers.jsonl \
        --min-cases 50
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from generation.answer_generator import RetrievedContext  # noqa: E402
from generation.ollama import OllamaGenerator  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden", type=Path, default=Path("evals/golden_set.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("evals/candidate_answers.jsonl"))
    parser.add_argument("--min-cases", type=int, default=50)
    parser.add_argument(
        "--model",
        default=os.getenv("OLLAMA_ANSWER_MODEL", "qwen2.5:7b"),
        help="Answer-generation model; defaults to OLLAMA_ANSWER_MODEL or qwen2.5:7b.",
    )
    parser.add_argument(
        "--base-url",
        default=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    )
    parser.add_argument("--timeout", type=float, default=600.0)
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in args.golden.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    if len(rows) < args.min_cases:
        raise SystemExit(
            f"Golden set has {len(rows)} cases; need at least {args.min_cases}."
        )

    generator = OllamaGenerator(
        model=args.model,
        base_url=args.base_url,
        timeout_seconds=args.timeout,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output_file:
        for position, row in enumerate(rows, start=1):
            case_id = str(row["case_id"])
            contexts = [
                RetrievedContext(
                    citation_id=index,
                    document_id=f"{case_id}-context-{index}",
                    chunk_id=f"{case_id}-context-{index}",
                    text=str(text),
                )
                for index, text in enumerate(row["contexts"], start=1)
            ]
            result = generator.generate(str(row["question"]), contexts)
            record = {"case_id": case_id, "answer": result.answer}
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            output_file.flush()
            print(f"[{position}/{len(rows)}] {case_id}", flush=True)

    print(f"Regenerated {len(rows)} answers with {args.model} -> {args.output}")


if __name__ == "__main__":
    main()
