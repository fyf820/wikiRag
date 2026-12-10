"""Download and prepare neural-bridge/rag-dataset-12000 for local use."""

import argparse
import json
from pathlib import Path
from typing import Iterable

from datasets import load_dataset

DATASET_ID = "neural-bridge/rag-dataset-12000"
DOCUMENT_DIR = Path("data/documents/huggingface")
EVAL_DIR = Path("data/eval")

FIELD_ALIASES = {
    "question": ("question", "query", "prompt"),
    "answer": ("answer", "answers", "response", "ground_truth", "ground-truth"),
    "context": ("context", "contexts", "passage", "passages", "document", "documents", "content", "text", "chunk"),
    "id": ("id", "doc_id", "document_id", "chunk_id"),
}


def first_available(row: dict, names: Iterable[str]):
    for name in names:
        if name in row:
            return row[name]
    return None


def as_text_list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [text for item in value if (text := str(item).strip())]
    return [str(value).strip()] if str(value).strip() else []


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def prepare() -> None:
    dataset = load_dataset(DATASET_ID)
    DOCUMENT_DIR.mkdir(parents=True, exist_ok=True)

    print("Dataset splits:")
    for split_name, split in dataset.items():
        print(f"  {split_name}: {len(split)} rows")
        print(f"  fields: {list(split.column_names)}")

    for split_name, split in dataset.items():
        raw_path = DOCUMENT_DIR / DATASET_ID.replace("/", "__") / f"{split_name}.jsonl"
        write_jsonl(raw_path, (dict(row) for row in split))
        print(f"Saved raw rows: {raw_path}")

        document_rows = []
        evaluation_rows = []

        for index, source in enumerate(split):
            row = dict(source)
            contexts = as_text_list(first_available(row, FIELD_ALIASES["context"]))
            question = first_available(row, FIELD_ALIASES["question"])
            answer = first_available(row, FIELD_ALIASES["answer"])
            source_id = first_available(row, FIELD_ALIASES["id"])
            source_id = str(source_id) if source_id is not None else None

            relevant_document_ids = []
            base_id = source_id or f"{split_name}-{index}"
            for context_index, context in enumerate(contexts):
                document_id = f"{base_id}-{context_index}"
                relevant_document_ids.append(document_id)
                document_rows.append({
                    "id": document_id,
                    "source_dataset": DATASET_ID,
                    "source_split": split_name,
                    "source_row": index,
                    "text": context,
                    "metadata": {key: value for key, value in row.items() if key not in FIELD_ALIASES["context"]},
                })

            if question is not None:
                answers = answer if isinstance(answer, list) else [answer] if answer is not None else []
                evaluation_rows.append({
                    "id": f"{split_name}-{index}",
                    "question": str(question),
                    "answers": [str(item) for item in answers],
                    "relevant_document_ids": relevant_document_ids,
                })

        documents_path = DOCUMENT_DIR / DATASET_ID.replace("/", "__") / f"{split_name}-documents.jsonl"
        evaluation_path = EVAL_DIR / f"{DATASET_ID.replace('/', '__')}-{split_name}-eval.jsonl"
        write_jsonl(documents_path, document_rows)
        write_jsonl(evaluation_path, evaluation_rows)
        print(f"Saved documents: {documents_path} ({len(document_rows)} rows)")
        print(f"Saved evaluation cases: {evaluation_path} ({len(evaluation_rows)} rows)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__name__)
    parser.parse_args()
    prepare()
