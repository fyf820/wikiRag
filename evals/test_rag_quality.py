"""Baseline-relative RAG quality regression gate.

Thresholds are set as: baseline_score - regression_tolerance
rather than an arbitrary absolute floor (e.g. 0.70 for everything).

A PR fails when a metric drops *more than its tolerance* below baseline.
This means:
- Faithfulness (factual accuracy): tight tolerance, small drops are regressions
- Answer completeness (coverage): looser tolerance, harder to measure reliably
- Context recall: very loose tolerance — often near 1.0 already

Usage:
    # Set baseline path (optional, defaults to evals/baseline_scores.json)
    export RAG_BASELINE_SCORES=evals/baseline_scores.json

    # Set results path (optional, defaults to evals/quality_results.json)
    export RAG_QUALITY_RESULTS=evals/quality_results.json

    pytest evals/test_rag_quality.py -v
"""

import json
import os
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BASELINE_PATH = Path(os.getenv("RAG_BASELINE_SCORES", "evals/baseline_scores.json"))
RESULTS_PATH = Path(
    os.getenv("RAG_QUALITY_RESULTS", "evals/quality_results.json")
)

# Regression tolerance per metric: how much a score may drop below baseline
# before CI fails. Expressed as absolute points (e.g. 0.05 = 5 percentage points).
#
# Rationale:
#   faithfulness        -> 0.05  (factual correctness is critical; small drops matter)
#   answer_relevancy    -> 0.07  (important but slightly more forgiving)
#   context_precision   -> 0.10  (provisional; measured on small sample)
#   context_recall      -> 0.15  (often near 1.0; noisy on small samples)
#   citation_support    -> 0.10  (provisional; small-sample measurement)
#   answer_completeness -> 0.15  (hardest to judge; lowest baseline scores)
REGRESSION_TOLERANCE = {
    "faithfulness": 0.05,
    "answer_relevancy": 0.07,
    "context_precision": 0.10,
    "context_recall": 0.15,
    "citation_support": 0.10,
    "answer_completeness": 0.15,
}

# Metric → where to find it in the results JSON
METRIC_LOCATIONS = {
    "faithfulness": ("ragas", "faithfulness"),
    "answer_relevancy": ("ragas", "answer_relevancy"),
    "context_precision": ("ragas", "context_precision"),
    "context_recall": ("ragas", "context_recall"),
    "citation_support": ("deepeval", "citation_support"),
    "answer_completeness": ("deepeval", "answer_completeness"),
}

# Metrics that have a full 50-case run (others are provisional on 10 cases)
FULL_RUN_METRICS = {"faithfulness", "answer_relevancy", "answer_completeness"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _get_metric_score(report: dict, metric: str):
    """Extract a metric score from the results JSON."""
    section, key = METRIC_LOCATIONS[metric]
    section_data = report.get(section, {})
    return section_data.get(key)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def baseline():
    data = _load_json(BASELINE_PATH)
    if not data:
        pytest.fail(
            f"Baseline scores file not found: {BASELINE_PATH}\n"
            "Create evals/baseline_scores.json with your measured baseline scores."
        )
    metrics = data.get("metrics", {})
    missing = [m for m in REGRESSION_TOLERANCE if m not in metrics]
    if missing:
        pytest.fail(
            f"Baseline missing metrics: {missing}. "
            f"Available: {list(metrics.keys())}"
        )
    return data


@pytest.fixture(scope="module")
def report():
    if not RESULTS_PATH.exists():
        pytest.fail(
            f"Quality report missing: {RESULTS_PATH}\n"
            "Run: python -m evals.run_quality_eval ... --output evals/quality_results.json"
        )
    data = _load_json(RESULTS_PATH)
    case_count = data.get("case_count", 0)
    if case_count < 10:
        pytest.fail(
            f"Quality report covers only {case_count} cases; need at least 10."
        )
    return data


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_report_case_count(report):
    """Ensure the eval report covers a meaningful number of cases."""
    count = report.get("case_count", 0)
    full = count >= 50
    partial = 10 <= count < 50
    assert full or partial, f"Only {count} cases evaluated (need >= 10)."

    if not full:
        pytest.exit(
            f"WARNING: Report covers {count} cases (not full 50). "
            "Thresholds are provisional; do not merge without full run.",
            returncode=0,
        )


@pytest.mark.parametrize("metric", sorted(REGRESSION_TOLERANCE.keys()))
def test_no_regression(baseline, report, metric):
    """Fail if a metric drops more than its tolerance below baseline."""
    baseline_score = baseline["metrics"][metric]
    tolerance = REGRESSION_TOLERANCE[metric]
    current_score = _get_metric_score(report, metric)

    # Skip metrics not present in this results run
    if current_score is None:
        pytest.skip(f"{metric} not present in results report")

    threshold = baseline_score - tolerance
    passed = current_score >= threshold

    # Build a human-readable message
    status = "PASS" if passed else "FAIL"
    run_type = "full 50-case" if metric in FULL_RUN_METRICS else "provisional (10-case)"
    msg = (
        f"\n  {metric} [{run_type}]"
        f"\n    baseline: {baseline_score:.3f}"
        f"\n    tolerance: -{tolerance:.2f} → threshold: {threshold:.3f}"
        f"\n    current:   {current_score:.3f}"
        f"\n    result:    {status}"
    )

    assert passed, msg


def test_baseline_is_documented(baseline):
    """Sanity check: baseline file has required fields."""
    assert "baseline_run_id" in baseline, "baseline missing baseline_run_id"
    assert "case_count" in baseline, "baseline missing case_count"
    assert "metrics" in baseline, "baseline missing metrics"
