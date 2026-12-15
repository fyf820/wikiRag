"""Fault-injection guard for the RAG grounding prompt.

This test ensures the prompt template in ``src.generation.answer_generator``
contains grounding instructions. If a future change removes "using only the
numbered passages" or "Do not invent sources", this test fails and CI turns red.

Run locally:
    pytest evals/test_fault_injection.py -v

CI behaviour:
    - Normal prompt → PASS (CI green)
    - Broken prompt (grounding removed) → FAIL (CI red)

This is the fault-injection demo for P1 (Eval Gate).
"""

from __future__ import annotations

import re

import pytest

from generation.answer_generator import build_prompt, RetrievedContext


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_contexts() -> list[RetrievedContext]:
    return [
        RetrievedContext(
            citation_id=1,
            document_id="doc-a",
            chunk_id="chunk-1",
            text="The first super bowl was held on January 15, 1967.",
        ),
        RetrievedContext(
            citation_id=2,
            document_id="doc-b",
            chunk_id="chunk-2",
            text="Einstein was born in Germany on 14 March 1879.",
        ),
    ]


# Grounding phrases that must appear in the prompt for the RAG to be safe.
GROUNDING_PHRASES = [
    "using only the numbered passages",
    "Do not invent sources",
    "Do not claim that evidence is missing",
]


def _build_broken_prompt() -> str:
    """Return a copy of the prompt with grounding instructions removed.

    This simulates a developer accidentally (or intentionally) deleting the
    grounding instruction from the RAG prompt.
    """
    normal = build_prompt("What is X?", _make_contexts())

    broken = normal
    # Remove the core grounding instruction.
    broken = broken.replace(
        "Answer the question using only the numbered passages below.\n", ""
    )
    # Remove the anti-hallucination instruction.
    broken = broken.replace("Do not invent sources, facts, or citation numbers.\n", "")
    # Remove the abstention instruction.
    broken = broken.replace(
        "If the passages do not contain enough evidence, say that clearly.\n", ""
    )
    # Remove the "do not claim evidence is missing" instruction.
    broken = broken.replace(
        "Do not claim that evidence is missing when the question itself states "
        "that requested items exist and a retrieved passage may support them.\n",
        "",
    )

    return broken


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestPromptGrounding:
    """The normal prompt must contain grounding language."""

    @pytest.mark.parametrize("phrase", GROUNDING_PHRASES)
    def test_prompt_contains_grounding_phrase(self, phrase):
        prompt = build_prompt("What is the capital of France?", _make_contexts())
        assert phrase.lower() in prompt.lower(), (
            f"Prompt is missing grounding phrase: {phrase!r}\n"
            f"Prompt start: {prompt[:200]!r}"
        )

    def test_prompt_mentions_citations(self):
        prompt = build_prompt("What is X?", _make_contexts())
        assert "[1]" in prompt or "citation" in prompt.lower()


class TestBrokenPromptDetection:
    """A prompt with grounding removed must be detected as broken.

    This is the fault-injection test: if someone removes grounding from the
    prompt, this test fails and CI turns red.
    """

    def test_broken_prompt_lacks_grounding(self):
        broken = _build_broken_prompt()
        for phrase in GROUNDING_PHRASES:
            assert phrase.lower() not in broken.lower(), (
                f"Broken prompt still contains grounding phrase {phrase!r} "
                f"— removal was not complete."
            )

    def test_broken_prompt_is_detectably_different_from_normal(self):
        normal = build_prompt("What is X?", _make_contexts())
        broken = _build_broken_prompt()
        assert normal != broken, "Broken prompt must differ from normal prompt."
        assert len(broken) < len(normal), (
            "Broken prompt should be shorter after removing grounding lines."
        )


# ---------------------------------------------------------------------------
# Screenshot helper (for README)
# ---------------------------------------------------------------------------

def test_print_prompt_diff(capsys):
    """Print the diff between normal and broken prompt for README screenshots.

    Run with: pytest evals/test_fault_injection.py::test_print_prompt_diff -s
    """
    normal = build_prompt("What is the capital of France?", _make_contexts())
    broken = _build_broken_prompt()

    normal_lines = normal.splitlines()
    broken_lines = broken.splitlines()

    print("\n" + "=" * 70)
    print("NORMAL PROMPT (grounding intact)")
    print("=" * 70)
    for i, line in enumerate(normal_lines[:12], 1):
        print(f"{i:3d}: {line}")
    print(f"    ... ({len(normal_lines) - 12} more lines)")

    print("\n" + "=" * 70)
    print("BROKEN PROMPT (grounding removed)")
    print("=" * 70)
    for i, line in enumerate(broken_lines[:12], 1):
        print(f"{i:3d}: {line}")
    print(f"    ... ({len(broken_lines) - 12} more lines)")
    print("=" * 70 + "\n")
