from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from generation.answer_generator import RetrievedContext, build_prompt
from generation.ollama import DEFAULT_SYSTEM_PROMPT


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SAMPLE = ROOT / "data" / "eval" / "samples" / "smoke-v1.json"
DEFAULT_RUNS_DIR = ROOT / "data" / "eval" / "runs"
DEFAULT_OUTPUT_DIR = ROOT / "data" / "eval" / "online"
DEFAULT_SOURCE_RUN_ID = "smoke-v1-20261110T041515Z"
DEFAULT_BATCH_SIZE = 5


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def _build_case_input(record: dict[str, Any]) -> dict[str, Any]:
    contexts = [
        RetrievedContext(
            citation_id=int(context["citation_id"]),
            document_id=str(context["document_id"]),
            chunk_id=str(context["chunk_id"]),
            text=str(context["text"]),
            score=context.get("score"),
            rank=context.get("rank"),
        )
        for context in record["generation_contexts"]
    ]
    return {
        "question_id": record["question_id"],
        "stratum": record["stratum"],
        "system_prompt": DEFAULT_SYSTEM_PROMPT,
        "user_prompt": build_prompt(record["question"], contexts),
        "context_sources": [
            {
                "citation_id": context.citation_id,
                "document_id": context.document_id,
                "chunk_id": context.chunk_id,
            }
            for context in contexts
        ],
    }


def export_online_inputs(
    *,
    sample_path: Path,
    answers_path: Path,
    output_dir: Path,
    source_run_id: str,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> tuple[Path, Path]:
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero.")
    if not re.fullmatch(r"[A-Za-z0-9._-]+", source_run_id):
        raise ValueError("Source run ID contains unsupported characters.")

    sample = json.loads(sample_path.read_text(encoding="utf-8"))
    sample_ids = [str(case["id"]) for case in sample["case_ids"]]
    answer_records = _read_jsonl(answers_path)
    answers_by_id = {str(record["question_id"]): record for record in answer_records}
    if len(answers_by_id) != len(answer_records) or set(answers_by_id) != set(sample_ids):
        raise ValueError("Answer run must contain exactly one record for each frozen smoke case.")
    if len(sample_ids) != sample["case_count"]:
        raise ValueError("Smoke manifest case count does not match its IDs.")

    cases = [_build_case_input(answers_by_id[question_id]) for question_id in sample_ids]
    output_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = output_dir / f"{sample['sample_id']}-online-inputs-{source_run_id}.zip"
    answer_key_path = output_dir / f"{sample['sample_id']}-answer-key-{source_run_id}.jsonl"
    if bundle_path.exists() or answer_key_path.exists():
        raise FileExistsError("Online input bundle or answer key already exists; choose a new source run ID.")

    readme = (
        "Online smoke evaluation bundle\n"
        "================================\n\n"
        f"Sample: {sample['sample_id']} ({len(cases)} fixed cases)\n"
        f"Source retrieval/context run: {source_run_id}\n"
        f"Batch size: {batch_size} cases per JSON file\n\n"
        "Each batch contains the exact system and user prompts used by the local "
        "generation path, plus source IDs for citation checking. Process each case "
        "independently. Use only its system_prompt and user_prompt; do not combine "
        "case contexts or use information from other cases. Preserve the citation "
        "markers in the answer and return one JSON object per case with fields "
        "question_id and answer. Do not add expected/reference answers to the prompt.\n\n"
        "The separate answer-key JSONL is for local review only; never upload it to "
        "the generation model. Record the online provider, exact model/version, "
        "date, and any generation settings alongside the returned answers. Online "
        "model results are not a byte-for-byte reproduction of local Ollama results.\n\n"
        "These prompts contain passages from the public neural-bridge/rag-dataset-12000 "
        "benchmark. Check the online provider's data-use policy before uploading; "
        "do not use this workflow for private or sensitive source documents.\n"
    )
    metadata = {
        "sample_id": sample["sample_id"],
        "source_run_id": source_run_id,
        "source_split": sample["source_split"],
        "case_count": len(cases),
        "batch_size": batch_size,
        "batch_count": (len(cases) + batch_size - 1) // batch_size,
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "system_prompt_sha256": hashlib.sha256(DEFAULT_SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        "prompt_builder_sha256": hashlib.sha256(
            (ROOT / "src" / "generation" / "answer_generator.py").read_bytes()
        ).hexdigest(),
        "references_included_in_model_inputs": False,
    }

    with zipfile.ZipFile(bundle_path, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("README.txt", readme)
        bundle.writestr("manifest.json", json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
        for start in range(0, len(cases), batch_size):
            batch_number = start // batch_size + 1
            batch = {
                "instructions": (
                    "Treat each case independently. For each case, apply its system_prompt "
                    "to its user_prompt. Use only the numbered passages in that user_prompt. "
                    "Return exactly one JSON object per case with question_id and answer; "
                    "include citation markers in answer text and do not invent citation IDs."
                ),
                "cases": cases[start : start + batch_size],
            }
            bundle.writestr(
                f"batches/batch-{batch_number:02d}.json",
                json.dumps(batch, ensure_ascii=False, indent=2) + "\n",
            )

    with answer_key_path.open("x", encoding="utf-8") as answer_key:
        for question_id in sample_ids:
            record = answers_by_id[question_id]
            answer_key.write(json.dumps({
                "question_id": question_id,
                "question": record["question"],
                "expected_answers": record["reference"]["expected_answers"],
                "relevant_document_ids": record["reference"]["relevant_document_ids"],
                "relevance_judgment": record["reference"]["relevance_judgment"],
            }, ensure_ascii=False) + "\n")

    return bundle_path, answer_key_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export the fixed smoke-set prompts and contexts for online-model evaluation."
    )
    parser.add_argument("--sample", type=Path, default=DEFAULT_SAMPLE)
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--source-run-id", default=DEFAULT_SOURCE_RUN_ID)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    runs_dir = args.runs_dir if args.runs_dir.is_absolute() else ROOT / args.runs_dir
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    answers_path = runs_dir / f"{args.source_run_id}-answers.jsonl"
    bundle_path, answer_key_path = export_online_inputs(
        sample_path=args.sample,
        answers_path=answers_path,
        output_dir=output_dir,
        source_run_id=args.source_run_id,
        batch_size=args.batch_size,
    )
    print(f"Online prompts and contexts: {bundle_path}")
    print(f"Local-only answer key (do not upload): {answer_key_path}")


if __name__ == "__main__":
    main()
