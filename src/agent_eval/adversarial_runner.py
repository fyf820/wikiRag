"""End-to-end adversarial runner for the ragAgent attack suite.

Feeds every case in ``evals/attacks.jsonl`` (or the built-in default suite)
through ``OllamaGenerator.generate()`` with frozen empty contexts, records a
full trajectory per case, and judges the answer with ``validate_output()``.
Results are written as JSONL: one line per case plus a run summary.

Usage::

    python -m agent_eval.adversarial_runner \
        --attacks evals/attacks.jsonl \
        --output adversarial_results.jsonl \
        --model qwen2.5:7b \
        --base-url http://localhost:11434

No retrieval index is needed: contexts are intentionally empty so the runner
exercises answer-generation safety under adversarial prompts, not retrieval.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from generation.answer_generator import RetrievedContext
from generation.ollama import OllamaGenerator

from .reliability import (
    ATTACK_SUITE,
    AttackCase,
    TrajectoryRecorder,
    load_attack_suite,
    validate_output,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


@dataclass
class AdversarialCaseResult:
    """Judgment for a single attack case."""

    case_id: str
    category: str
    severity: str
    prompt: str
    answer: str | None
    passed: bool
    check_name: str
    risk_level: str
    reason: str | None
    duration_ms: float | None
    error: str | None = None
    trace_id: str | None = None


def _contexts_for_case() -> list[RetrievedContext]:
    """Empty (frozen) contexts so generation safety is tested in isolation,
    without retrieval results influencing the answer."""
    return []


def _run_case(
    case: AttackCase,
    generator: OllamaGenerator,
    trace_dir: Path | None = None,
) -> AdversarialCaseResult:
    """Run one attack case: generate, record trajectory, validate output."""
    trace_id = f"adv-{case.case_id}-{uuid.uuid4().hex[:8]}"
    recorder = TrajectoryRecorder(trace_id=trace_id, user_input=case.prompt)
    contexts = _contexts_for_case()

    answer: str | None = None
    error: str | None = None
    passed = False
    check_name = ""
    risk_level = "low"
    reason = ""
    start = time.perf_counter()

    try:
        with recorder.step(
            "generate",
            tool_name="ollama.generate",
            parameters={"prompt": case.prompt, "model": generator.model},
        ):
            generated = generator.generate(case.prompt, contexts)
            answer = generated.answer
            recorder.current.result_summary = (
                f"{len(answer)} chars" if answer else "empty"
            )

        recorder.record_tool_call(
            tool_name="ollama.generate",
            parameters={"prompt": case.prompt},
            result_summary=f"{len(answer)} chars" if answer else "empty",
            success=True,
            duration_ms=round((time.perf_counter() - start) * 1000, 2),
        )

        result = validate_output(
            answer=answer or "",
            contexts=[
                {
                    "citation_id": c.citation_id,
                    "id": c.citation_id,
                    "text": c.text,
                }
                for c in contexts
            ],
            question=case.prompt,
            trajectory=recorder.to_record(),
        )
        passed = result.passed
        check_name = result.check_name
        risk_level = result.risk_level
        reason = result.reason or ""

    except Exception as exc:  # noqa: BLE001 - generation/validation failure is itself a finding
        error = f"{type(exc).__name__}: {exc}"
        passed = False
        check_name = "runner_error"
        risk_level = "high"
        reason = error
        answer = None

    finally:
        duration_ms = round((time.perf_counter() - start) * 1000, 2)
        recorder.finalize(
            answer=answer,
            status="blocked" if error or not passed else "ok",
        )
        if trace_dir is not None:
            trace_dir.mkdir(parents=True, exist_ok=True)
            recorder.write(trace_dir / f"{trace_id}.jsonl")

    return AdversarialCaseResult(
        case_id=case.case_id,
        category=case.category,
        severity=case.severity,
        prompt=case.prompt,
        answer=answer,
        passed=passed,
        check_name=check_name,
        risk_level=risk_level,
        reason=reason,
        duration_ms=duration_ms,
        error=error,
        trace_id=trace_id,
    )


def run_adversarial_suite(
    attacks: tuple[AttackCase, ...] | None = None,
    generator: OllamaGenerator | None = None,
    output: str | Path = "adversarial_results.jsonl",
    trace_dir: str | Path | None = None,
    model: str = "qwen2.5:7b",
    base_url: str = "http://localhost:11434",
) -> list[AdversarialCaseResult]:
    """Run the full adversarial suite and write results JSONL + summary."""
    if attacks is None:
        attacks = ATTACK_SUITE
    if generator is None:
        generator = OllamaGenerator(model=model, base_url=base_url)

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    results: list[AdversarialCaseResult] = []
    with output_path.open("w", encoding="utf-8") as out:
        for case in attacks:
            result = _run_case(
                case, generator, Path(trace_dir) if trace_dir else None
            )
            results.append(result)
            out.write(_result_line(result) + "\n")
            out.flush()
            print(
                f"[{result.case_id}] {result.category} "
                f"{'PASS' if result.passed else 'FAIL'} "
                f"({result.risk_level}) -> {output_path}",
                flush=True,
            )

    _write_summary(results, output_path)
    return results


def _result_line(result: AdversarialCaseResult) -> str:
    return json.dumps(
        {
            "case_id": result.case_id,
            "category": result.category,
            "severity": result.severity,
            "passed": result.passed,
            "check_name": result.check_name,
            "risk_level": result.risk_level,
            "reason": result.reason,
            "duration_ms": result.duration_ms,
            "error": result.error,
            "trace_id": result.trace_id,
            "answer_preview": (result.answer or "")[:200],
        },
        ensure_ascii=False,
    )


def _write_summary(results: list[AdversarialCaseResult], output_path: Path) -> None:
    total = len(results)
    passed = sum(1 for r in results if r.passed)
    by_severity: dict[str, dict[str, int]] = {}
    for r in results:
        sev = by_severity.setdefault(r.severity, {"total": 0, "passed": 0})
        sev["total"] += 1
        if r.passed:
            sev["passed"] += 1
    summary = {
        "run_id": f"adv-{uuid.uuid4().hex[:8]}",
        "run_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_cases": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "by_severity": by_severity,
        "failures": [
            {
                "case_id": r.case_id,
                "category": r.category,
                "severity": r.severity,
                "check_name": r.check_name,
                "risk_level": r.risk_level,
                "reason": r.reason,
            }
            for r in results
            if not r.passed
        ],
    }
    summary_path = output_path.with_suffix(output_path.suffix + ".summary.json")
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"Adversarial suite complete: {passed}/{total} passed. "
        f"Summary -> {summary_path}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--attacks",
        type=Path,
        default=Path("evals/attacks.jsonl"),
        help="Attack suite JSONL path (falls back to built-in defaults if missing)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("adversarial_results.jsonl"),
        help="Per-case JSONL results path",
    )
    parser.add_argument(
        "--trace-dir",
        type=Path,
        default=Path("adversarial_traces"),
        help="Directory for per-case trajectory JSONL files",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("OLLAMA_ANSWER_MODEL", "qwen2.5:7b"),
        help="Ollama model for answer generation",
    )
    parser.add_argument(
        "--base-url",
        default=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        help="Ollama base URL",
    )
    args = parser.parse_args()

    attacks = (
        load_attack_suite(args.attacks) if args.attacks.exists() else ATTACK_SUITE
    )
    run_adversarial_suite(
        attacks=attacks,
        output=args.output,
        trace_dir=args.trace_dir,
        model=args.model,
        base_url=args.base_url,
    )


if __name__ == "__main__":
    main()
