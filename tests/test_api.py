"""Unit tests for the FastAPI production surface and read-only DuckDB store."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pytest
from fastapi.testclient import TestClient

from doc_intel import __version__
from doc_intel.api import create_app
from doc_intel.parsers.base import DocumentParser, ParsedDocument
from doc_intel.schema import (
    ClauseField,
    ContractExtraction,
    ExtractionMetadata,
    ExtractionResult,
    PartiesField,
    ScalarField,
)
from doc_intel.store import AnalyticsStore, FieldEvalScore


def _sample_extraction() -> ContractExtraction:
    return ContractExtraction(
        agreement_date=ScalarField(
            value="2020-01-15", source_quote="dated January 15, 2020"
        ),
        effective_date=ScalarField(value=None, source_quote=None),
        expiration_date=ScalarField(value=None, source_quote=None),
        parties=PartiesField(
            values=["Acme Corp."], source_quote="between Acme Corp."
        ),
        governing_law=ScalarField(value="Delaware", source_quote="laws of Delaware"),
        renewal_term=ClauseField(present=False, summary=None, source_quote=None),
        non_compete=ClauseField(present=False, summary=None, source_quote=None),
        cap_on_liability=ClauseField(present=False, summary=None, source_quote=None),
        uncapped_liability=ClauseField(present=False, summary=None, source_quote=None),
    )


class _FakeParser(DocumentParser):
    def __init__(self, name: str) -> None:
        self.name = name

    def parse(self, pdf_path: Path) -> ParsedDocument:
        md = "# Contract\ndated January 15, 2020 between Acme Corp. laws of Delaware"
        return ParsedDocument(
            filename=pdf_path.name,
            parser_name=self.name,
            markdown=md,
            page_count=2,
            char_count=len(md),
            parse_time_s=0.12,
        )


class _FakeExtractor:
    def __init__(self, model: str, max_retries: int) -> None:
        self.model = model
        self.max_retries = max_retries
        self.calls: list[ParsedDocument] = []

    def extract(self, document: ParsedDocument) -> ExtractionResult:
        self.calls.append(document)
        return ExtractionResult(
            metadata=ExtractionMetadata(
                filename=document.filename,
                parser=document.parser_name,
                model=self.model,
                page_count=document.page_count,
                parse_time_s=document.parse_time_s,
                extract_time_s=0.45,
                input_tokens=500,
                output_tokens=120,
                estimated_cost_usd=0.000147,
                truncated=False,
                extracted_at="2026-12-10T18:00:00+00:00",
                attempts=1,
            ),
            extraction=_sample_extraction(),
            validation_status="valid",
            validation_errors=[],
        )


def _seed_duckdb(db_path: Path) -> tuple[str, str]:
    ext = _sample_extraction()
    with AnalyticsStore(db_path) as store:
        run_a = store.create_run(
            parser="docling",
            model="gemini-2.5-flash",
            dataset_path="data/curated",
            doc_count=1,
            run_id="run-docling-1",
        )
        res_a = ExtractionResult(
            metadata=ExtractionMetadata(
                filename="contract_a.pdf",
                parser="docling",
                model="gemini-2.5-flash",
                page_count=3,
                parse_time_s=2.5,
                extract_time_s=1.2,
                input_tokens=1000,
                output_tokens=200,
                estimated_cost_usd=0.00027,
                truncated=False,
                extracted_at="2026-12-10T10:00:00+00:00",
            ),
            extraction=ext,
        )
        store.save_extraction(
            run_a,
            "contract_a.pdf",
            "short_digital",
            "License",
            "docling",
            "gemini-2.5-flash",
            res_a,
        )
        store.finalize_run(run_a)
        store.save_eval_scores(
            [
                FieldEvalScore(
                    run_id=run_a,
                    filename="contract_a.pdf",
                    bucket="short_digital",
                    field_name="agreement_date",
                    field_type="date",
                    gt_present=True,
                    pred_present=True,
                    gt_value="2020-01-15",
                    pred_value="2020-01-15",
                    exact_match=True,
                    span_overlap_f1=1.0,
                    tp=1,
                    error_type="tp",
                ),
            ]
        )

        run_b = store.create_run(
            parser="gemini-pdf",
            model="gemini-2.5-flash",
            dataset_path="data/curated",
            doc_count=1,
            run_id="run-gemini-2",
        )
        res_b = ExtractionResult(
            metadata=ExtractionMetadata(
                filename="contract_a.pdf",
                parser="gemini-pdf",
                model="gemini-2.5-flash",
                page_count=3,
                parse_time_s=0.01,
                extract_time_s=1.8,
                input_tokens=1400,
                output_tokens=190,
                estimated_cost_usd=0.000324,
                truncated=False,
                extracted_at="2026-12-10T11:00:00+00:00",
            ),
            extraction=ext,
        )
        store.save_extraction(
            run_b,
            "contract_a.pdf",
            "short_digital",
            "License",
            "gemini-pdf",
            "gemini-2.5-flash",
            res_b,
        )
        store.finalize_run(run_b)
        store.save_eval_scores(
            [
                FieldEvalScore(
                    run_id=run_b,
                    filename="contract_a.pdf",
                    bucket="short_digital",
                    field_name="agreement_date",
                    field_type="date",
                    gt_present=True,
                    pred_present=True,
                    gt_value="2020-01-15",
                    pred_value="2020-01-15",
                    exact_match=True,
                    span_overlap_f1=0.9,
                    tp=1,
                    error_type="tp",
                ),
            ]
        )
    return run_a, run_b


def test_health_with_and_without_db(tmp_path: Path) -> None:
    missing_db = tmp_path / "missing.duckdb"
    client_no_db = TestClient(create_app(db_path=missing_db))
    resp = client_no_db.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["version"] == __version__
    assert body["supported_parsers"] == ["docling", "gemini-pdf"]
    assert body["db_exists"] is False

    present_db = tmp_path / "analytics.duckdb"
    _seed_duckdb(present_db)
    client_with_db = TestClient(create_app(db_path=present_db))
    resp2 = client_with_db.get("/health")
    assert resp2.status_code == 200
    assert resp2.json()["db_exists"] is True


def test_extract_happy_path_forwards_options(tmp_path: Path) -> None:
    captured: list[tuple[str, int, _FakeExtractor]] = []

    def _make_parser(name: str) -> DocumentParser:
        if name not in ("docling", "gemini-pdf"):
            raise ValueError(f"Unknown parser '{name}'")
        return _FakeParser(name)

    def _make_extractor(model: str, retries: int) -> _FakeExtractor:
        ext = _FakeExtractor(model=model, max_retries=retries)
        captured.append((model, retries, ext))
        return ext

    app = create_app(
        db_path=tmp_path / "analytics.duckdb",
        parser_factory=_make_parser,
        extractor_factory=_make_extractor,
    )
    client = TestClient(app)

    resp = client.post(
        "/extract?parser=gemini-pdf&model=gemini-2.5-pro&max_retries=2",
        files={"file": ("../nested/sample_contract.pdf", b"%PDF-1.4 fake", "application/pdf")},
    )
    assert resp.status_code == 200
    payload = ExtractionResult.model_validate(resp.json())
    assert payload.metadata.filename == "sample_contract.pdf"
    assert payload.metadata.parser == "gemini-pdf"
    assert payload.metadata.model == "gemini-2.5-pro"
    assert payload.extraction.agreement_date.value == "2020-01-15"
    assert payload.validation_status == "valid"

    assert len(captured) == 1
    assert captured[0][0] == "gemini-2.5-pro"
    assert captured[0][1] == 2
    assert captured[0][2].calls[0].filename == "sample_contract.pdf"


def test_extract_validation_errors_and_missing_api_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _make_parser(name: str) -> DocumentParser:
        if name not in ("docling", "gemini-pdf"):
            raise ValueError(f"Unknown parser '{name}'")
        return _FakeParser(name)

    app = create_app(
        db_path=tmp_path / "analytics.duckdb",
        parser_factory=_make_parser,
        extractor_factory=lambda m, r: _FakeExtractor(m, r),
        max_upload_bytes=10,
    )
    client = TestClient(app)

    # Non-PDF upload -> 400
    resp_txt = client.post(
        "/extract",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert resp_txt.status_code == 400

    # Empty upload -> 400
    resp_empty = client.post(
        "/extract",
        files={"file": ("empty.pdf", b"", "application/pdf")},
    )
    assert resp_empty.status_code == 400

    # Oversized upload -> 413
    resp_big = client.post(
        "/extract",
        files={"file": ("big.pdf", b"%PDF-1.4 oversized", "application/pdf")},
    )
    assert resp_big.status_code == 413

    # Invalid parser -> 400
    resp_parser = client.post(
        "/extract?parser=unknown",
        files={"file": ("ok.pdf", b"%PDF-1.4", "application/pdf")},
    )
    assert resp_parser.status_code == 400

    # Missing GEMINI_API_KEY when require_api_key=True -> 503
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    app_key_req = create_app(
        db_path=tmp_path / "analytics.duckdb",
        parser_factory=_make_parser,
        extractor_factory=lambda m, r: _FakeExtractor(m, r),
        require_api_key=True,
    )
    client_key_req = TestClient(app_key_req)
    resp_key = client_key_req.post(
        "/extract",
        files={"file": ("ok.pdf", b"%PDF-1.4", "application/pdf")},
    )
    assert resp_key.status_code == 503


def test_metrics_without_db_file(tmp_path: Path) -> None:
    missing_db = tmp_path / "does_not_exist.duckdb"
    client = TestClient(create_app(db_path=missing_db))

    resp = client.get("/metrics")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_runs"] == 0
    assert data["runs"] == []
    assert data["active_run"] is None
    assert data["comparison"] is None

    resp_missing_run = client.get("/metrics?run_id=some-id")
    assert resp_missing_run.status_code == 404


def test_metrics_with_populated_duckdb(tmp_path: Path) -> None:
    db_path = tmp_path / "analytics.duckdb"
    run_a, run_b = _seed_duckdb(db_path)

    client = TestClient(create_app(db_path=db_path))
    resp = client.get("/metrics")
    assert resp.status_code == 200
    data = resp.json()

    assert data["total_runs"] == 2
    assert len(data["runs"]) == 2
    assert data["active_run"]["run_id"] == run_b
    assert data["overall"]["precision"] == 1.0
    assert data["overall"]["recall"] == 1.0
    assert len(data["by_field_type"]) == 1
    assert len(data["by_field"]) == 1
    assert len(data["by_bucket"]) == 1
    assert data["comparison"] is not None
    assert data["comparison"]["run_a"]["summary"]["run_id"] == run_a
    assert data["comparison"]["run_b"]["summary"]["run_id"] == run_b

    # Query specific run_id
    resp_specific = client.get(f"/metrics?run_id={run_a}")
    assert resp_specific.status_code == 200
    assert resp_specific.json()["active_run"]["run_id"] == run_a

    # Missing run_id -> 404
    resp_404 = client.get("/metrics?run_id=nonexistent")
    assert resp_404.status_code == 404


def test_analytics_store_read_only_mode(tmp_path: Path) -> None:
    db_path = tmp_path / "ro.duckdb"
    run_a, run_b = _seed_duckdb(db_path)

    with AnalyticsStore(db_path, read_only=True) as ro_store:
        assert ro_store.read_only is True
        runs = ro_store.list_runs()
        assert len(runs) == 2
        assert ro_store.get_latest_run_id() == run_b
        assert ro_store.get_run_summary(run_a) is not None
        with pytest.raises(duckdb.InvalidInputException):
            ro_store.conn.execute("DELETE FROM runs")
