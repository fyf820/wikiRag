import json
import zipfile

from evaluation.export_online_smoke_inputs import export_online_inputs


def test_online_export_splits_references_from_model_inputs(tmp_path):
    sample_path = tmp_path / "sample.json"
    answers_path = tmp_path / "answers.jsonl"
    output_dir = tmp_path / "online"
    sample_path.write_text(
        json.dumps({
            "sample_id": "smoke-test",
            "source_split": "test",
            "case_count": 2,
            "case_ids": [{"id": "test-1"}, {"id": "test-2"}],
        }),
        encoding="utf-8",
    )
    records = [
        {
            "question_id": f"test-{index}",
            "stratum": "direct_factual",
            "question": f"What is fact {index}?",
            "reference": {
                "expected_answers": [f"secret reference {index}"],
                "relevant_document_ids": [f"doc-{index}"],
                "relevance_judgment": "relevant",
            },
            "generation_contexts": [
                {
                    "citation_id": 1,
                    "document_id": f"doc-{index}",
                    "chunk_id": f"chunk-{index}",
                    "text": f"Fact {index} is stated here.",
                }
            ],
        }
        for index in (1, 2)
    ]
    answers_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )

    bundle_path, answer_key_path = export_online_inputs(
        sample_path=sample_path,
        answers_path=answers_path,
        output_dir=output_dir,
        source_run_id="test-run",
        batch_size=1,
    )

    with zipfile.ZipFile(bundle_path) as bundle:
        batch_paths = sorted(
            name for name in bundle.namelist() if name.startswith("batches/")
        )
        assert batch_paths == [
            "batches/batch-01.json",
            "batches/batch-02.json",
        ]
        exported_cases = [
            json.loads(bundle.read(path))["cases"][0]
            for path in batch_paths
        ]
        exported_text = "\n".join(
            bundle.read(path).decode("utf-8") for path in bundle.namelist()
        )

    assert [case["question_id"] for case in exported_cases] == ["test-1", "test-2"]
    assert "[1] Fact 1 is stated here." in exported_cases[0]["user_prompt"]
    assert exported_cases[0]["context_sources"][0]["document_id"] == "doc-1"
    assert "secret reference" not in exported_text
    assert "expected_answers" not in exported_text

    answer_key = [
        json.loads(line)
        for line in answer_key_path.read_text(encoding="utf-8").splitlines()
    ]
    assert answer_key[0]["expected_answers"] == ["secret reference 1"]
