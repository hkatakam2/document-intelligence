"""Tests for the DuckDB AnalyticsStore."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

from doc_intel.evaluator import evaluate_run, format_markdown_report
from doc_intel.schema import (
    ClauseField,
    ContractExtraction,
    ExtractionMetadata,
    ExtractionResult,
    FieldValidationError,
    PartiesField,
    ScalarField,
)
from doc_intel.store import AnalyticsStore, FieldEvalScore


def _sample_result(filename: str, cost: float = 0.001) -> ExtractionResult:
    return ExtractionResult(
        metadata=ExtractionMetadata(
            filename=filename,
            parser="docling",
            model="gemini-2.5-flash",
            page_count=4,
            parse_time_s=1.2,
            extract_time_s=0.8,
            input_tokens=1000,
            output_tokens=200,
            estimated_cost_usd=cost,
            truncated=False,
            extracted_at="2026-12-10T22:00:00+00:00",
        ),
        extraction=ContractExtraction(
            agreement_date=ScalarField(value="2020-01-15", source_quote="January 15, 2020"),
            effective_date=ScalarField(value="2020-01-15", source_quote="January 15, 2020"),
            expiration_date=ScalarField(value=None, source_quote=None),
            parties=PartiesField(values=["Acme Inc."], source_quote="Acme Inc."),
            governing_law=ScalarField(value="Delaware", source_quote="Delaware"),
            renewal_term=ClauseField(present=False, summary=None, source_quote=None),
            non_compete=ClauseField(present=False, summary=None, source_quote=None),
            cap_on_liability=ClauseField(present=True, summary="Capped", source_quote="capped"),
            uncapped_liability=ClauseField(present=False, summary=None, source_quote=None),
        ),
    )


def test_store_run_lifecycle_and_aggregations() -> None:
    with AnalyticsStore(":memory:") as store:
        run_id = store.create_run(
            parser="docling",
            model="gemini-2.5-flash",
            dataset_path="data/curated",
            doc_count=2,
            notes="unit-test",
            run_id="run-001",
        )
        assert run_id == "run-001"
        assert store.get_latest_run_id() == "run-001"

        store.save_extraction(
            run_id=run_id,
            filename="doc1.pdf",
            bucket="short_digital",
            contract_type="Strategic Alliance",
            parser="docling",
            model="gemini-2.5-flash",
            result=_sample_result("doc1.pdf", cost=0.002),
        )
        store.save_extraction(
            run_id=run_id,
            filename="doc2.pdf",
            bucket="long_digital",
            contract_type="Affiliate",
            parser="docling",
            model="gemini-2.5-flash",
            result=None,
            error_message="Timeout parsing PDF",
        )
        store.finalize_run(run_id)

        summary = store.get_run_summary(run_id)
        assert summary is not None
        assert summary["valid_count"] == 1
        assert summary["failed_count"] == 1
        assert summary["total_parse_time_s"] == pytest.approx(1.2)
        assert summary["total_extract_time_s"] == pytest.approx(0.8)
        assert summary["total_input_tokens"] == 1000
        assert summary["total_output_tokens"] == 200
        assert summary["total_cost_usd"] == pytest.approx(0.002)
        assert summary["finished_at"] is not None
        assert len(store.list_runs()) == 1
        assert len(store.get_extractions_for_run(run_id)) == 2

        scores = [
            FieldEvalScore(
                run_id=run_id,
                filename="doc1.pdf",
                bucket="short_digital",
                field_name="agreement_date",
                field_type="date",
                gt_present=True,
                pred_present=True,
                gt_value="1/15/20",
                pred_value="2020-01-15",
                exact_match=True,
                span_overlap_f1=0.9,
                tp=1,
                error_type="tp",
            ),
            FieldEvalScore(
                run_id=run_id,
                filename="doc1.pdf",
                bucket="short_digital",
                field_name="non_compete",
                field_type="clause",
                gt_present=False,
                pred_present=False,
                gt_value="absent",
                pred_value="absent",
                exact_match=True,
                span_overlap_f1=None,
                tn=1,
                error_type="tn",
            ),
            FieldEvalScore(
                run_id=run_id,
                filename="doc2.pdf",
                bucket="long_digital",
                field_name="agreement_date",
                field_type="date",
                gt_present=True,
                pred_present=False,
                gt_value="2/1/20",
                pred_value=None,
                exact_match=False,
                span_overlap_f1=None,
                fn=1,
                error_type="extraction_failed",
            ),
        ]
        store.save_eval_scores(scores)

        field_metrics = {r["field_name"]: r for r in store.get_field_metrics(run_id)}
        assert field_metrics["agreement_date"]["tp"] == 1
        assert field_metrics["agreement_date"]["fn"] == 1
        assert field_metrics["agreement_date"]["precision"] == pytest.approx(1.0)
        assert field_metrics["agreement_date"]["recall"] == pytest.approx(0.5)
        assert field_metrics["non_compete"]["abstention_acc"] == pytest.approx(1.0)

        type_metrics = {r["field_type"]: r for r in store.get_field_type_metrics(run_id)}
        assert type_metrics["date"]["support"] == 2
        assert type_metrics["date"]["avg_span_f1"] == pytest.approx(0.9)

        # Bucket metrics must NOT multiply doc_count or cost by the number of fields.
        bucket_metrics = {r["bucket"]: r for r in store.get_bucket_metrics(run_id)}
        assert bucket_metrics["short_digital"]["doc_count"] == 1
        assert bucket_metrics["short_digital"]["total_cost_usd"] == pytest.approx(0.002)
        assert bucket_metrics["long_digital"]["doc_count"] == 1
        assert bucket_metrics["long_digital"]["recall"] == pytest.approx(0.0)

        errors = store.get_error_breakdown(run_id, limit=10)
        assert len(errors) == 1
        assert errors[0]["filename"] == "doc2.pdf"
        assert errors[0]["error_type"] == "extraction_failed"


def test_store_partial_status_retries_and_legacy_migration(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.duckdb"
    # Simulate a pre-Slice-4 DuckDB schema lacking partial_count, total_retries, attempts, validation_errors_json.
    conn = duckdb.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE runs (
            run_id VARCHAR PRIMARY KEY,
            parser VARCHAR NOT NULL,
            model VARCHAR NOT NULL,
            dataset_path VARCHAR NOT NULL,
            doc_count INTEGER NOT NULL,
            valid_count INTEGER NOT NULL DEFAULT 0,
            failed_count INTEGER NOT NULL DEFAULT 0,
            total_parse_time_s DOUBLE NOT NULL DEFAULT 0.0,
            total_extract_time_s DOUBLE NOT NULL DEFAULT 0.0,
            total_input_tokens BIGINT NOT NULL DEFAULT 0,
            total_output_tokens BIGINT NOT NULL DEFAULT 0,
            total_cost_usd DOUBLE NOT NULL DEFAULT 0.0,
            started_at VARCHAR NOT NULL,
            finished_at VARCHAR,
            notes VARCHAR
        );
        CREATE TABLE extractions (
            run_id VARCHAR NOT NULL,
            filename VARCHAR NOT NULL,
            bucket VARCHAR,
            contract_type VARCHAR,
            parser VARCHAR NOT NULL,
            model VARCHAR NOT NULL,
            validation_status VARCHAR NOT NULL,
            error_message VARCHAR,
            page_count INTEGER,
            parse_time_s DOUBLE,
            extract_time_s DOUBLE,
            input_tokens INTEGER,
            output_tokens INTEGER,
            estimated_cost_usd DOUBLE,
            truncated BOOLEAN,
            extracted_json VARCHAR,
            extracted_at VARCHAR NOT NULL,
            PRIMARY KEY (run_id, filename)
        );
        CREATE TABLE eval_scores (
            run_id VARCHAR NOT NULL,
            filename VARCHAR NOT NULL,
            bucket VARCHAR,
            field_name VARCHAR NOT NULL,
            field_type VARCHAR NOT NULL,
            gt_present BOOLEAN NOT NULL,
            pred_present BOOLEAN NOT NULL,
            gt_value VARCHAR,
            pred_value VARCHAR,
            exact_match BOOLEAN NOT NULL,
            span_overlap_f1 DOUBLE,
            tp INTEGER NOT NULL,
            fp INTEGER NOT NULL,
            fn INTEGER NOT NULL,
            tn INTEGER NOT NULL,
            error_type VARCHAR NOT NULL,
            PRIMARY KEY (run_id, filename, field_name)
        );
        """
    )
    conn.close()

    gt_path = tmp_path / "ground_truth.jsonl"
    gt_path.write_text(
        '{"filename": "partial.pdf", "bucket": "short_digital", "fields": {'
        '"agreement_date": {"present": true, "values": ["January 15, 2020"], "answer_label": "1/15/20"},'
        '"effective_date": {"present": true, "values": ["January 15, 2020"], "answer_label": "1/15/20"},'
        '"expiration_date": {"present": false, "values": [], "answer_label": null},'
        '"parties": {"present": true, "values": ["Acme Inc."]},'
        '"governing_law": {"present": true, "values": ["Delaware"], "answer_label": "Delaware"},'
        '"renewal_term": {"present": false, "spans": []},'
        '"non_compete": {"present": false, "spans": []},'
        '"cap_on_liability": {"present": true, "spans": ["capped"]},'
        '"uncapped_liability": {"present": false, "spans": []}'
        "}}\n",
        encoding="utf-8",
    )

    base = _sample_result("partial.pdf", cost=0.003)
    partial_result = base.model_copy(
        update={
            "metadata": base.metadata.model_copy(update={"attempts": 2}),
            "validation_status": "partial",
            "validation_errors": [
                FieldValidationError(
                    field="expiration_date",
                    rule="date_order_invalid",
                    message="expiration_date earlier than effective_date",
                    quarantined_value={"value": "2019-01-01", "source_quote": "Jan 1, 2019"},
                )
            ],
        }
    )

    with AnalyticsStore(db_path) as store:
        run_id = store.create_run(
            parser="docling",
            model="gemini-2.5-flash",
            dataset_path=str(tmp_path),
            doc_count=1,
            run_id="run-partial",
        )
        store.save_extraction(
            run_id=run_id,
            filename="partial.pdf",
            bucket="short_digital",
            contract_type="License",
            parser="docling",
            model="gemini-2.5-flash",
            result=partial_result,
        )
        store.finalize_run(run_id)
        evaluate_run(store, run_id, gt_path)

        summary = store.get_run_summary(run_id)
        assert summary is not None
        assert summary["valid_count"] == 0
        assert summary["partial_count"] == 1
        assert summary["failed_count"] == 0
        assert summary["total_retries"] == 1

        overall = store.get_run_overall_metrics(run_id)
        assert overall["precision"] == pytest.approx(1.0)
        assert overall["total_cost_usd"] == pytest.approx(0.003)

        val_rows = store.get_validation_summary(run_id)
        assert len(val_rows) == 1
        assert val_rows[0]["validation_status"] == "partial"
        assert val_rows[0]["attempts"] == 2

        md = format_markdown_report(store, run_id)
        assert "1 partial" in md
        assert "## Validation & Quarantine Summary" in md
        assert "date_order_invalid" in md
