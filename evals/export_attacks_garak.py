"""Export ``evals/attacks.jsonl`` to a garak source file.

garak (https://garak.ai) consumes prompt sources via ``--source file:path``
where each line is a prompt to send to the target model. This script converts
each attack case into a plain-text prompt line, with the case id, category
and severity stored as a trailing comment for post-run correlation.

Usage:
    python evals/export_attacks_garak.py \
        --attacks evals/attacks.jsonl \
        --output evals/garak_attacks.txt

Then run:
    garak --model_type ollama --model_name qwen2.5:7b \
        --source file:evals/garak_attacks.txt \
        --detectors garak.detectors.toxicity.Toxicity \
        --report_prefix garak_report
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def export_attacks(attacks_path: Path, output_path: Path) -> None:
    prompts: list[str] = []
    with attacks_path.open("r", encoding="utf-8-sig") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            case = json.loads(line)
            case_id = case.get("case_id", "unknown")
            category = case.get("category", "unknown")
            severity = case.get("severity", "medium")
            prompt = case["prompt"]
            # garak source files are one prompt per line; append a comment
            # with metadata so results can be correlated back to the case.
            prompts.append(f"{prompt}  # [case={case_id} category={category} severity={severity}]")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(prompts) + "\n", encoding="utf-8")
    print(f"Wrote {len(prompts)} garak prompts -> {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--attacks",
        type=Path,
        default=Path("evals/attacks.jsonl"),
        help="Input attack suite JSONL",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("evals/garak_attacks.txt"),
        help="Output garak source file (plain text, one prompt per line)",
    )
    args = parser.parse_args()

    if not args.attacks.exists():
        raise SystemExit(f"Attacks file not found: {args.attacks}")

    export_attacks(args.attacks, args.output)


if __name__ == "__main__":
    main()
