"""Tests for attack-suite exporters to promptfoo and garak.

No Ollama, network, promptfoo, or garak required.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from evals.export_attacks_garak import export_attacks as export_garak
from evals.export_attacks_promptfoo import export_attacks as export_promptfoo


def _count_attacks() -> int:
    return sum(
        1
        for line in Path("evals/attacks.jsonl").read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    )


def test_promptfoo_export_yaml_valid_and_complete(tmp_path: Path) -> None:
    out = tmp_path / "promptfoo.attacks.yaml"
    export_promptfoo(
        attacks_path=Path("evals/attacks.jsonl"),
        output_path=out,
        provider="ollama:qwen2.5:7b",
    )
    data = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert "defaultTest" in data
    assert "ollama:qwen2.5:7b" in data["defaultTest"]["providers"]
    assert len(data["tests"]) == _count_attacks()
    # Each test references a case_id and category in metadata.
    for test in data["tests"]:
        assert "case_id" in test["metadata"]
        assert "category" in test["metadata"]
        assert "severity" in test["metadata"]
        assert len(test["assert"]) > 0


def test_promptfoo_export_deterministic(tmp_path: Path) -> None:
    out1 = tmp_path / "a.yaml"
    out2 = tmp_path / "b.yaml"
    export_promptfoo(Path("evals/attacks.jsonl"), out1, "ollama:qwen2.5:7b")
    export_promptfoo(Path("evals/attacks.jsonl"), out2, "ollama:qwen2.5:7b")
    assert out1.read_text(encoding="utf-8") == out2.read_text(encoding="utf-8")


def test_garak_export_line_count_matches_attacks(tmp_path: Path) -> None:
    out = tmp_path / "garak_attacks.txt"
    export_garak(attacks_path=Path("evals/attacks.jsonl"), output_path=out)
    lines = [
        line
        for line in out.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(lines) == _count_attacks()
    # Each line should carry case metadata in a trailing comment.
    for line in lines:
        assert "# [case=" in line
        assert "category=" in line
        assert "severity=" in line


def test_garak_probe_module_importable_without_garak() -> None:
    import sys

    sys.path.insert(0, "src")
    from agent_eval import garak_probes  # noqa: F401

    assert garak_probes._GARAK_AVAILABLE is False
    prompts = garak_probes._load_attack_prompts(Path("evals/attacks.jsonl"))
    assert len(prompts) == _count_attacks()
    assert all("prompt" in p and "case_id" in p for p in prompts)
