"""Thin FastAPI production surface for the Document Intelligence Pipeline."""

from __future__ import annotations

import os
import tempfile
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import duckdb
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, ConfigDict

from doc_intel import __version__
from doc_intel.evaluator import build_comparison_data
from doc_intel.extractor import ContractExtractor
from doc_intel.parsers import DocumentParser, SUPPORTED_PARSERS, get_parser
from doc_intel.schema import ExtractionResult
from doc_intel.store import AnalyticsStore
from doc_intel.tracing import (
    configure_tracing,
    flush_tracing,
    set_span_attributes,
    trace_span,
)

load_dotenv(override=True)


class HealthResponse(BaseModel):
    """Liveness and service configuration payload."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"]
    version: str
    supported_parsers: list[str]
    default_parser: str
    default_model: str
    db_exists: bool


class MetricsResponse(BaseModel):
    """Aggregated DuckDB evaluation, cost, and parser comparison payload."""

    model_config = ConfigDict(extra="forbid")

    db_path: str
    total_runs: int
    runs: list[dict[str, Any]]
    active_run: dict[str, Any] | None = None
    overall: dict[str, Any] | None = None
    by_field_type: list[dict[str, Any]] = []
    by_field: list[dict[str, Any]] = []
    by_bucket: list[dict[str, Any]] = []
    comparison: dict[str, Any] | None = None


def _sanitize_pdf_filename(raw_name: str | None) -> str:
    candidate = Path(raw_name or "upload.pdf").name
    if not candidate or candidate in {".", ".."}:
        return "upload.pdf"
    return candidate


def create_app(
    db_path: Path | str | None = None,
    parser_factory: Callable[[str], DocumentParser] | None = None,
    extractor_factory: Callable[[str, int], ContractExtractor] | None = None,
    max_upload_bytes: int | None = None,
    require_api_key: bool | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application with optional test overrides."""
    resolved_db = Path(
        db_path
        if db_path is not None
        else os.getenv("ANALYTICS_DB_PATH", "data/analytics.duckdb")
    )
    resolved_parser_factory = parser_factory or get_parser
    resolved_extractor_factory = extractor_factory or (
        lambda model_name, retries: ContractExtractor(
            model=model_name, max_retries=retries
        )
    )
    resolved_max_bytes = (
        max_upload_bytes
        if max_upload_bytes is not None
        else int(os.getenv("MAX_UPLOAD_MB", "25")) * 1024 * 1024
    )
    should_require_key = (
        require_api_key if require_api_key is not None else extractor_factory is None
    )
    default_parser = os.getenv("DEFAULT_PARSER", "docling")
    default_model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        configure_tracing(enabled=False)
        try:
            yield
        finally:
            flush_tracing()

    api = FastAPI(
        title="Document Intelligence Pipeline API",
        description=(
            "Extract strictly typed, grounded JSON records from commercial contract PDFs "
            "using Docling or Gemini native multimodal parsing with Pydantic v2 validation."
        ),
        version=__version__,
        lifespan=lifespan,
    )

    @api.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        """Liveness check returning supported parsers and DuckDB availability."""
        return HealthResponse(
            status="ok",
            version=__version__,
            supported_parsers=list(SUPPORTED_PARSERS),
            default_parser=default_parser,
            default_model=default_model,
            db_exists=resolved_db.is_file(),
        )

    @api.post("/extract", response_model=ExtractionResult, tags=["extraction"])
    async def extract_contract(
        file: UploadFile = File(..., description="Commercial contract PDF file."),
        parser: str = Query(
            default=default_parser,
            description=f"Parser backend ({', '.join(SUPPORTED_PARSERS)}).",
        ),
        model: str | None = Query(
            default=None,
            description="Optional Gemini model override supporting Structured Outputs.",
        ),
        max_retries: int = Query(
            default=1,
            ge=0,
            le=3,
            description="Maximum validation-feedback retries on semantic/grounding errors.",
        ),
    ) -> ExtractionResult:
        """Parse an uploaded PDF and extract validated contract fields as JSON."""
        filename = _sanitize_pdf_filename(file.filename)
        content_type = (file.content_type or "").lower()
        if not filename.lower().endswith(".pdf") and content_type != "application/pdf":
            raise HTTPException(
                status_code=400,
                detail="Only PDF uploads (.pdf / application/pdf) are supported.",
            )

        payload = await file.read()
        if not payload:
            raise HTTPException(status_code=400, detail="Uploaded PDF file is empty.")
        if len(payload) > resolved_max_bytes:
            raise HTTPException(
                status_code=413,
                detail=(
                    f"Uploaded file ({len(payload)} bytes) exceeds max allowed size "
                    f"of {resolved_max_bytes} bytes."
                ),
            )

        try:
            parser_instance = resolved_parser_factory(parser)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if should_require_key and not os.getenv("GEMINI_API_KEY"):
            raise HTTPException(
                status_code=503,
                detail="GEMINI_API_KEY is not configured on the server.",
            )

        chosen_model = model or default_model
        extractor = resolved_extractor_factory(chosen_model, max_retries)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_pdf = Path(tmpdir) / filename
            tmp_pdf.write_bytes(payload)

            try:
                with trace_span(
                    "api.extract",
                    kind="CHAIN",
                    attributes={
                        "doc.filename": filename,
                        "doc.parser": parser_instance.name,
                        "llm.model_name": chosen_model,
                    },
                ) as doc_span:
                    with trace_span(
                        "parse",
                        kind="TOOL",
                        attributes={
                            "doc.filename": filename,
                            "doc.parser": parser_instance.name,
                        },
                    ) as parse_span:
                        parsed = parser_instance.parse(tmp_pdf)
                        set_span_attributes(
                            parse_span,
                            {
                                "doc.page_count": parsed.page_count,
                                "doc.char_count": parsed.char_count,
                                "parse.latency_s": parsed.parse_time_s,
                            },
                        )

                    result = extractor.extract(parsed)
                    set_span_attributes(
                        doc_span,
                        {
                            "validation.status": result.validation_status,
                            "validation.attempts": result.metadata.attempts,
                            "validation.error_count": len(result.validation_errors),
                            "llm.cost_usd": result.metadata.estimated_cost_usd,
                        },
                    )
                    return result
            finally:
                flush_tracing()

    @api.get("/metrics", response_model=MetricsResponse, tags=["analytics"])
    def metrics(
        run_id: str | None = Query(
            default=None,
            description="Optional DuckDB run_id to inspect (defaults to latest run).",
        ),
    ) -> MetricsResponse:
        """Return aggregated DuckDB evaluation, cost, and parser comparison metrics."""
        if not resolved_db.is_file():
            if run_id is not None:
                raise HTTPException(
                    status_code=404,
                    detail=f"Run '{run_id}' not found (analytics database does not exist).",
                )
            return MetricsResponse(
                db_path=str(resolved_db),
                total_runs=0,
                runs=[],
            )

        try:
            with AnalyticsStore(resolved_db, read_only=True) as store:
                runs = store.list_runs()
                target_id = run_id or store.get_latest_run_id()

                active_run: dict[str, Any] | None = None
                overall: dict[str, Any] | None = None
                by_field_type: list[dict[str, Any]] = []
                by_field: list[dict[str, Any]] = []
                by_bucket: list[dict[str, Any]] = []

                if target_id is not None:
                    active_run = store.get_run_summary(target_id)
                    if active_run is None:
                        raise HTTPException(
                            status_code=404,
                            detail=f"Run not found: {target_id}",
                        )
                    overall = store.get_run_overall_metrics(target_id)
                    by_field_type = store.get_field_type_metrics(target_id)
                    by_field = store.get_field_metrics(target_id)
                    by_bucket = store.get_bucket_metrics(target_id)
                elif run_id is not None:
                    raise HTTPException(
                        status_code=404,
                        detail=f"Run not found: {run_id}",
                    )

                comparison: dict[str, Any] | None = None
                docling_id = store.get_latest_run_id_by_parser("docling")
                gemini_id = store.get_latest_run_id_by_parser("gemini-pdf")
                if docling_id and gemini_id:
                    try:
                        comparison = build_comparison_data(store, docling_id, gemini_id)
                    except ValueError:
                        comparison = None

                return MetricsResponse(
                    db_path=str(resolved_db),
                    total_runs=len(runs),
                    runs=runs,
                    active_run=active_run,
                    overall=overall,
                    by_field_type=by_field_type,
                    by_field=by_field,
                    by_bucket=by_bucket,
                    comparison=comparison,
                )
        except duckdb.IOException as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Analytics database is temporarily unavailable or locked: {exc}",
            ) from exc

    return api


app = create_app()
