"""Optional OpenTelemetry / OpenInference tracing for local Arize Phoenix."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace import Status, StatusCode

DEFAULT_PHOENIX_ENDPOINT = "http://localhost:6006/v1/traces"
_MAX_ATTR_LEN = 4000
_CONFIGURED_PROVIDER: TracerProvider | None = None


def _resolve_endpoint(raw_endpoint: str) -> str:
    cleaned = raw_endpoint.strip().rstrip("/")
    if cleaned.endswith(":6006"):
        return f"{cleaned}/v1/traces"
    return cleaned


def configure_tracing(
    enabled: bool = False,
    endpoint: str | None = None,
    project_name: str = "doc-intel",
) -> bool:
    """Enable OTLP HTTP tracing to Arize Phoenix when requested or configured via env."""
    global _CONFIGURED_PROVIDER

    env_endpoint = os.getenv("PHOENIX_COLLECTOR_ENDPOINT", "").strip()
    if not enabled and not endpoint and not env_endpoint:
        return False

    if _CONFIGURED_PROVIDER is not None:
        return True

    resolved = _resolve_endpoint(endpoint or env_endpoint or DEFAULT_PHOENIX_ENDPOINT)
    resource = Resource.create(
        {
            "service.name": "doc-intel",
            "openinference.project.name": project_name,
        }
    )
    provider = TracerProvider(resource=resource)
    exporter = OTLPSpanExporter(endpoint=resolved, timeout=2)
    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    _CONFIGURED_PROVIDER = provider
    return True


def flush_tracing(timeout_millis: int = 2000) -> None:
    """Flush pending spans if a TracerProvider was configured."""
    if _CONFIGURED_PROVIDER is not None:
        _CONFIGURED_PROVIDER.force_flush(timeout_millis=timeout_millis)


def _format_attr_value(value: Any) -> str | int | float | bool | None:
    if value is None:
        return None
    if isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value[:_MAX_ATTR_LEN]
    return json.dumps(value, default=str)[:_MAX_ATTR_LEN]


def set_span_attributes(span: Any, attributes: dict[str, Any]) -> None:
    """Attach sanitized primitive or JSON-serialized attributes to an active span."""
    if span is None:
        return
    for key, raw_val in attributes.items():
        formatted = _format_attr_value(raw_val)
        if formatted is not None:
            span.set_attribute(key, formatted)


@contextmanager
def trace_span(
    name: str,
    kind: str = "CHAIN",
    attributes: dict[str, Any] | None = None,
) -> Iterator[Any]:
    """Start an OpenInference-tagged OpenTelemetry span (no-op when tracing is unconfigured)."""
    tracer = trace.get_tracer("doc_intel")
    with tracer.start_as_current_span(name) as span:
        span.set_attribute("openinference.span.kind", kind)
        if attributes:
            set_span_attributes(span, attributes)
        try:
            yield span
        except Exception as exc:
            span.record_exception(exc)
            span.set_status(Status(StatusCode.ERROR, str(exc)))
            raise
