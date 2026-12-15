"""Token, cost, and latency tracking for RAG LLM spans.

Uses OpenTelemetry spans (via the shared rag-agent tracer) when available.
Falls back to a no-op context manager when OpenTelemetry is not installed so
lightweight deterministic tests can run without the optional tracing extra.

Follows Langfuse skill best practices:

- Descriptive span names
- Explicit input/output attributes
- flush() before script exit
- Proper error recording
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Any, Iterator

try:
    from opentelemetry import trace
    from opentelemetry.trace import Status, StatusCode

    tracer = trace.get_tracer("rag-agent")
    _OTEL_AVAILABLE = True
except Exception:  # pragma: no cover - exercised in minimal CI envs
    trace = None
    Status = None
    StatusCode = None
    tracer = None
    _OTEL_AVAILABLE = False


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Rough cost estimate in USD."""
    rates: dict[str, float] = {
        "qwen2.5:7b": 0.0002,
        "qwen2.5:3b": 0.0001,
        "gpt-4o-mini": 0.00015,
        "gpt-4o": 0.005,
    }
    rate = rates.get(model, 0.0002)
    total_tokens = prompt_tokens + completion_tokens
    return round(total_tokens * rate / 1000, 6)


@contextmanager
def traced_llm_call(
    model: str,
    operation: str = "llm.call",
    **extra_attributes: Any,
) -> Iterator[dict[str, Any]]:
    """Wrap an LLM call with OpenTelemetry spans for token/cost/latency.

    The yielded ``metrics`` dict lets the caller record
    ``prompt_tokens`` and ``completion_tokens`` after the call returns,
    at which point cost is computed and attached to the span.
    """
    start = time.perf_counter()
    metrics: dict[str, Any] = {"start_time": start}

    if not _OTEL_AVAILABLE or tracer is None:
        try:
            yield metrics
        finally:
            metrics["latency_ms"] = round((time.perf_counter() - start) * 1000, 2)
        return

    attributes = {
        "llm.model": model,
        "llm.operation": operation,
        **extra_attributes,
    }

    with tracer.start_as_current_span(operation, attributes=attributes) as span:
        span.set_status(Status(StatusCode.OK))
        try:
            yield metrics
        except Exception as exc:
            span.set_attribute("error.type", type(exc).__name__)
            span.set_status(Status(StatusCode.ERROR))
            raise
        finally:
            duration_ms = (time.perf_counter() - start) * 1000
            span.set_attribute("llm.latency_ms", round(duration_ms, 2))
            metrics["latency_ms"] = round(duration_ms, 2)

            if "prompt_tokens" in metrics and "completion_tokens" in metrics:
                prompt_tokens = int(metrics["prompt_tokens"])
                completion_tokens = int(metrics["completion_tokens"])
                total_tokens = prompt_tokens + completion_tokens
                cost = estimate_cost_usd(model, prompt_tokens, completion_tokens)
                span.set_attribute("llm.prompt_tokens", prompt_tokens)
                span.set_attribute("llm.completion_tokens", completion_tokens)
                span.set_attribute("llm.total_tokens", total_tokens)
                span.set_attribute("llm.cost_usd", cost)
