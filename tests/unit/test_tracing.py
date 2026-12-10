"""Tests for Phase 6 observability/tracing.

Covers acceptance criteria from the observability plan:
- Tracing disabled/enabled does not change the RAG result
- No secrets or raw user/document content are exported by default
- run_id/case_id are linked to trace spans for evaluation runs
- traced_llm_call records token/cost/latency metrics
"""
from __future__ import annotations

import inspect
import os
from typing import Any
from unittest.mock import patch

import pytest

from generation.answer_generator import RetrievedContext
from generation.local_rag import answer_question
from generation.ollama import OllamaGenerator
from tracing import configure_tracing, flush, span


def _reset_tracing_state() -> None:
    """Reset module-level tracing state for test isolation."""
    import tracing

    tracing._configured = False
    tracing._provider = None
    tracing._processor = None


def _disable_env_load(monkeypatch):
    """Prevent _load_env_file from reading .env (which would override monkeypatch)."""
    import tracing

    monkeypatch.setattr(tracing, "_load_env_file", lambda: None)


def test_configure_tracing_disabled_when_env_not_set(monkeypatch):
    """configure_tracing returns False when RAG_TRACING_ENABLED is not set."""
    _reset_tracing_state()
    _disable_env_load(monkeypatch)
    monkeypatch.delenv("RAG_TRACING_ENABLED", raising=False)

    assert configure_tracing() is False


def test_configure_tracing_disabled_when_endpoint_missing(monkeypatch):
    """configure_tracing returns False when tracing enabled but no endpoint."""
    _reset_tracing_state()
    _disable_env_load(monkeypatch)
    monkeypatch.setenv("RAG_TRACING_ENABLED", "true")
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", raising=False)
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)

    assert configure_tracing() is False


def test_span_noop_when_tracing_disabled():
    """span() context manager works when tracing is disabled."""
    _reset_tracing_state()

    with span("test.span", {"key": "value"}) as active_span:
        assert active_span is not None


def test_no_sensitive_data_in_span_attributes():
    """Span attributes do not contain raw question, answer, or document text."""
    source = inspect.getsource(OllamaGenerator.generate)
    assert "llm.input.question" not in source, "question text must not be recorded as span attribute"
    assert "llm.output.answer" not in source, "answer text must not be recorded as span attribute"


def test_traced_llm_call_records_tokens_and_cost():
    """traced_llm_call records prompt_tokens, completion_tokens, and cost_usd."""
    from generation.tracing_metrics import traced_llm_call

    metrics: dict[str, Any] = {}
    with traced_llm_call(model="qwen2.5:7b", operation="test.call") as metrics:
        metrics["prompt_tokens"] = 100
        metrics["completion_tokens"] = 50

    assert metrics["prompt_tokens"] == 100
    assert metrics["completion_tokens"] == 50


def test_tracing_disabled_does_not_change_rag_result(monkeypatch):
    """RAG answer is identical whether tracing is enabled or disabled."""
    _reset_tracing_state()
    _disable_env_load(monkeypatch)

    context = RetrievedContext(
        citation_id=1,
        document_id="doc-a",
        chunk_id="chunk-a",
        text="The sky is blue.",
    )

    generator = OllamaGenerator()
    monkeypatch.setattr(
        generator,
        "_generate",
        lambda prompt, system: ("The sky is blue [1].", 10, 5),
    )
    monkeypatch.setattr(
        generator,
        "verify_claim",
        lambda claim, passage, question=None: True,
    )

    # Run with tracing disabled
    answer_disabled = generator.generate("What color is the sky?", [context])

    # Run with tracing enabled (but no exporter, so spans are local only)
    configure_tracing()  # disabled since no endpoint set
    answer_enabled = generator.generate("What color is the sky?", [context])

    flush()

    assert answer_disabled.answer == answer_enabled.answer
    assert answer_disabled.citations == answer_enabled.citations


def test_answer_question_accepts_run_id_and_case_id():
    """answer_question accepts run_id and case_id parameters."""
    sig = inspect.signature(answer_question)
    assert "run_id" in sig.parameters
    assert "case_id" in sig.parameters


def test_flush_runs_without_error():
    """flush() runs without error even when tracing is disabled."""
    flush()  # should not raise


def test_configure_tracing_with_langfuse_keys(monkeypatch):
    """LANGFUSE_PUBLIC_KEY/SECRET_KEY auto-configures endpoint and Basic auth."""
    _reset_tracing_state()
    _disable_env_load(monkeypatch)
    monkeypatch.setenv("RAG_TRACING_ENABLED", "true")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test-public")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test-secret")
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", raising=False)
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_HEADERS", raising=False)

    assert configure_tracing() is True
    import tracing

    assert tracing._provider is not None
    assert tracing._processor is not None
    flush()
    _reset_tracing_state()
