"""Tests for optional OpenTelemetry / Arize Phoenix tracing."""

from __future__ import annotations

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from doc_intel.tracing import configure_tracing, set_span_attributes, trace_span


def test_configure_tracing_disabled_by_default(monkeypatch) -> None:
    monkeypatch.delenv("PHOENIX_COLLECTOR_ENDPOINT", raising=False)
    assert configure_tracing(enabled=False) is False

    # trace_span should work cleanly as a no-op when unconfigured.
    with trace_span("noop_span", kind="CHAIN", attributes={"doc.filename": "a.pdf"}) as span:
        set_span_attributes(span, {"validation.status": "valid", "ignored": None})


def test_trace_spans_record_openinference_attributes() -> None:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("doc_intel")

    # Exercise trace_span with a patched global tracer lookup or local provider.
    original_get_tracer = trace.get_tracer
    trace.get_tracer = lambda name, *args, **kwargs: provider.get_tracer(name)
    try:
        with trace_span("document_pipeline", kind="CHAIN", attributes={"doc.filename": "c.pdf"}):
            with trace_span("parse", kind="TOOL", attributes={"doc.page_count": 4}):
                pass
            with trace_span("extract", kind="LLM", attributes={"llm.model_name": "gemini-2.5-flash"}):
                pass
            with trace_span("validate", kind="GUARDRAIL", attributes={"validation.passed": True}):
                pass
    finally:
        trace.get_tracer = original_get_tracer

    spans = exporter.get_finished_spans()
    by_name = {s.name: s for s in spans}
    assert set(by_name.keys()) == {"document_pipeline", "parse", "extract", "validate"}
    assert by_name["document_pipeline"].attributes["openinference.span.kind"] == "CHAIN"
    assert by_name["parse"].attributes["openinference.span.kind"] == "TOOL"
    assert by_name["extract"].attributes["openinference.span.kind"] == "LLM"
    assert by_name["validate"].attributes["openinference.span.kind"] == "GUARDRAIL"
    assert by_name["extract"].attributes["llm.model_name"] == "gemini-2.5-flash"
    assert by_name["validate"].attributes["validation.passed"] is True
