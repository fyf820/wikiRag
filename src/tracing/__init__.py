"""Langfuse tracing for RAG pipeline.

Uses OpenTelemetry OTLP exporter to send traces to Langfuse (Cloud or self-hosted).
Follows Langfuse skill best practices:

- Proper span hierarchy with descriptive names
- flush() before script exit (forces the async OTLP processor to drain)
- Explicit input/output on traces
- Import Langfuse/OTel AFTER loading environment variables

Tracing is opt-in: it stays disabled unless ``RAG_TRACING_ENABLED=true`` and an
OTLP traces endpoint is configured via ``OTEL_EXPORTER_OTLP_TRACES_ENDPOINT``
(or ``OTEL_EXPORTER_OTLP_ENDPOINT``). Export failures are logged but never turn a
successful answer into a failed request.
"""
from __future__ import annotations

import logging
import os
import base64
from contextlib import contextmanager
from typing import Any, Iterator

try:
    from opentelemetry import trace
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor
    from opentelemetry.trace import Status, StatusCode

    _OTEL_AVAILABLE = True
except Exception:  # pragma: no cover - exercised in minimal CI envs
    trace = None  # type: ignore[assignment]
    OTLPSpanExporter = None  # type: ignore[assignment,misc]
    Resource = None  # type: ignore[assignment,misc]
    TracerProvider = None  # type: ignore[assignment,misc]
    BatchSpanProcessor = None  # type: ignore[assignment,misc]
    Status = None  # type: ignore[assignment,misc]
    StatusCode = None  # type: ignore[assignment,misc]
    _OTEL_AVAILABLE = False

LOGGER = logging.getLogger(__name__)

_configured = False
_provider: TracerProvider | None = None
_processor: BatchSpanProcessor | None = None


def _load_env_file() -> None:
    """Load ``.env`` if python-dotenv is installed (optional dependency).

    Kept optional so the ``tracing`` extra does not force python-dotenv on
    consumers that export their variables another way.
    """
    try:
        from dotenv import load_dotenv  # type: ignore[import-not-found]
    except Exception:
        return
    load_dotenv()


def _parse_otlp_headers(headers: str | None) -> dict[str, str] | None:
    """Parse ``OTEL_EXPORTER_OTLP_HEADERS`` into a dict.

    Supports the standard ``key=value,key2=value2`` form, and also accepts a
    bare bearer token (e.g. ``Bearer sk-lf-...``) as an ``Authorization``
    header, which is what Langfuse self-hosted OTLP endpoints expect.
    """
    if not headers:
        return None
    result: dict[str, str] = {}
    for part in headers.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" in part:
            key, value = part.split("=", 1)
            result[key.strip()] = value.strip()
        else:
            # Bare token -> treat as Authorization header value.
            result["authorization"] = part
    return result or None


def configure_tracing() -> bool:
    """Configure OpenTelemetry tracing with a Langfuse OTLP exporter.

    Reads ``RAG_TRACING_ENABLED``, ``OTEL_EXPORTER_OTLP_TRACES_ENDPOINT``
    (or ``OTEL_EXPORTER_OTLP_ENDPOINT``), ``OTEL_EXPORTER_OTLP_HEADERS``, and
    ``OTEL_SERVICE_NAME`` from the environment (``.env`` is loaded if available).

    Returns ``True`` when tracing is active; ``False`` when it is disabled or
    misconfigured. A ``False`` return is not fatal: the RAG path still works,
    it just produces no spans.
    """
    global _configured, _provider, _processor
    if _configured:
        return True

    if not _OTEL_AVAILABLE:
        return False

    _load_env_file()

    if os.getenv("RAG_TRACING_ENABLED", "").strip().lower() not in {
        "1",
        "true",
        "yes",
        "on",
    }:
        return False

    endpoint = (
        os.getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
        or os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
    )
    headers = _parse_otlp_headers(os.getenv("OTEL_EXPORTER_OTLP_HEADERS"))

    # If Langfuse-specific keys are provided and no explicit headers/endpoint
    # are set, auto-configure for Langfuse Cloud OTLP ingestion:
    #   endpoint: https://cloud.langfuse.com/api/public/otel/v1/traces
    #   auth:     Authorization: Basic base64(public_key:secret_key)
    public_key = os.getenv("LANGFUSE_PUBLIC_KEY")
    secret_key = os.getenv("LANGFUSE_SECRET_KEY")
    if public_key and secret_key:
        if not endpoint:
            endpoint = "https://cloud.langfuse.com/api/public/otel/v1/traces"
        if headers is None:
            auth_string = f"{public_key}:{secret_key}"
            encoded = base64.b64encode(auth_string.encode()).decode()
            headers = {
                "authorization": f"Basic {encoded}",
                "x-langfuse-ingestion-version": "4",
            }

    if not endpoint:
        LOGGER.warning(
            "RAG_TRACING_ENABLED=true but no OTLP traces endpoint is set. "
            "Set OTEL_EXPORTER_OTLP_TRACES_ENDPOINT (or OTEL_EXPORTER_OTLP_ENDPOINT). "
            "Tracing will be disabled."
        )
        return False

    try:
        exporter = OTLPSpanExporter(endpoint=endpoint, headers=headers)
        provider = TracerProvider(
            resource=Resource.create({
                "service.name": os.getenv("OTEL_SERVICE_NAME", "rag-agent"),
            })
        )
        processor = BatchSpanProcessor(exporter)
        provider.add_span_processor(processor)
        trace.set_tracer_provider(provider)
        _provider = provider
        _processor = processor
        _configured = True
        LOGGER.info("Langfuse OTLP tracing configured successfully -> %s", endpoint)
        return True
    except Exception:
        LOGGER.exception("Could not initialize Langfuse OTLP tracing")
        return False


def flush(timeout_millis: int = 5000) -> None:
    """Flush pending traces to Langfuse. Call before script exit.

    OpenTelemetry's :class:`BatchSpanProcessor` exports spans in the
    background, so a short-lived CLI process can exit while spans are still
    queued. This forces the processor to drain and shuts down the provider.
    """
    global _processor, _provider
    if _processor is not None:
        try:
            _processor.force_flush(timeout_millis=timeout_millis)
        except Exception:
            pass
    if _provider is not None:
        try:
            _provider.shutdown()
        except Exception:
            pass


def get_langfuse() -> Any:
    """Get the Langfuse client instance (always None in OTLP-only mode).

    Kept for backwards compatibility with :mod:`generation.tracing_metrics`.
    """
    return None


@contextmanager
def span(name: str, attributes: dict[str, Any] | None = None) -> Iterator[Any | None]:
    """Start an OpenTelemetry span compatible with Langfuse export."""
    if not _OTEL_AVAILABLE or trace is None:
        yield None
        return

    tracer = trace.get_tracer("rag-agent")
    safe_attributes = {
        key: value
        for key, value in (attributes or {}).items()
        if isinstance(value, (str, bool, int, float))
    }
    with tracer.start_as_current_span(
        name,
        attributes=safe_attributes,
        record_exception=False,
        set_status_on_exception=False,
    ) as active_span:
        try:
            yield active_span
        except Exception as exc:
            active_span.set_attribute("error.type", type(exc).__name__)
            active_span.set_status(Status(StatusCode.ERROR))
            raise
