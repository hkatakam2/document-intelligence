"""Tests for DuckDB parser comparison queries and Markdown formatting."""

from __future__ import annotations

import pytest

from doc_intel.evaluator import build_comparison_data, format_comparison_markdown
from doc_intel.schema import ClauseField, ContractExtraction, PartiesField, ScalarField
from doc_intel.store import AnalyticsStore, FieldEvalScore


def _sample_extraction() -> ContractExtraction:
    return ContractExtraction(
        agreement_date=ScalarField(value="2020-01-15", source_quote="January 15, 2020"),
        effective_date=ScalarField(value=None, source_quote=None),
        expiration_date=ScalarField(value=None, source_quote=None),
        parties=PartiesField(values=["Acme Corp."], source_quote="Acme Corp."),
        governing_law=ScalarField(value="Delaware", source_quote="Delaware"),
        renewal_term=ClauseField(present=False, summary=None, source_quote=None),
        non_compete=ClauseField(present=False, summary=None, source_quote=None),
        cap_on_liability=ClauseField(present=False, summary=None, source_quote=None),
        uncapped_liability=ClauseField(present=False, summary=None, source_quote=None),
    )


def _seed_store(store: AnalyticsStore) -> tuple[str, str]:
    from doc_intel.schema import ExtractionMetadata, ExtractionResult

    ext = _sample_extraction()
    run_a = store.create_run(
        parser="docling",
        model="gemini-2.5-flash",
        dataset_path="data/curated",
        doc_count=2,
        run_id="run-docling",
    )
    for fn, bucket, p_t, e_t, in_tok in [
        ("scan.pdf", "scanned_or_messy", 4.0, 2.0, 1200),
        ("clean.pdf", "short_digital", 1.5, 1.5, 900),
    ]:
        res = ExtractionResult(
            metadata=ExtractionMetadata(
                filename=fn,
                parser="docling",
                model="gemini-2.5-flash",
                page_count=3,
                parse_time_s=p_t,
                extract_time_s=e_t,
                input_tokens=in_tok,
                output_tokens=200,
                estimated_cost_usd=0.0003,
                truncated=False,
                extracted_at="2026-12-10T00:00:00+00:00",
            ),
            extraction=ext,
        )
        store.save_extraction(run_a, fn, bucket, "License", "docling", "gemini-2.5-flash", res)
    store.finalize_run(run_a)

    store.save_eval_scores(
        [
            FieldEvalScore(
                run_id=run_a,
                filename="scan.pdf",
                bucket="scanned_or_messy",
                field_name="agreement_date",
                field_type="date",
                gt_present=True,
                pred_present=False,
                exact_match=False,
                fn=1,
                error_type="false_negative",
            ),
            FieldEvalScore(
                run_id=run_a,
                filename="clean.pdf",
                bucket="short_digital",
                field_name="parties",
                field_type="entity",
                gt_present=True,
                pred_present=True,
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
        doc_count=2,
        run_id="run-gemini-pdf",
    )
    for fn, bucket, p_t, e_t, in_tok in [
        ("scan.pdf", "scanned_or_messy", 0.02, 3.0, 1800),
        ("clean.pdf", "short_digital", 0.01, 2.0, 1400),
    ]:
        res = ExtractionResult(
            metadata=ExtractionMetadata(
                filename=fn,
                parser="gemini-pdf",
                model="gemini-2.5-flash",
                page_count=3,
                parse_time_s=p_t,
                extract_time_s=e_t,
                input_tokens=in_tok,
                output_tokens=220,
                estimated_cost_usd=0.0004,
                truncated=False,
                extracted_at="2026-12-10T00:05:00+00:00",
            ),
            extraction=ext,
        )
        store.save_extraction(
            run_b, fn, bucket, "License", "gemini-pdf", "gemini-2.5-flash", res
        )
    store.finalize_run(run_b)

    store.save_eval_scores(
        [
            FieldEvalScore(
                run_id=run_b,
                filename="scan.pdf",
                bucket="scanned_or_messy",
                field_name="agreement_date",
                field_type="date",
                gt_present=True,
                pred_present=True,
                exact_match=True,
                span_overlap_f1=1.0,
                tp=1,
                error_type="tp",
            ),
            FieldEvalScore(
                run_id=run_b,
                filename="clean.pdf",
                bucket="short_digital",
                field_name="parties",
                field_type="entity",
                gt_present=True,
                pred_present=True,
                exact_match=True,
                span_overlap_f1=1.0,
                tp=1,
                error_type="tp",
            ),
        ]
    )
    return run_a, run_b


def test_comparison_queries_and_markdown_output() -> None:
    with AnalyticsStore(":memory:") as store:
        run_a, run_b = _seed_store(store)

        assert store.get_latest_run_id_by_parser("docling") == run_a
        assert store.get_latest_run_id_by_parser("gemini-pdf") == run_b
        assert store.get_latest_run_id_by_parser("missing") is None

        overall_a = store.get_run_overall_metrics(run_a)
        overall_b = store.get_run_overall_metrics(run_b)
        assert overall_a["f1"] == pytest.approx(0.6667)
        assert overall_b["f1"] == pytest.approx(1.0)
        assert overall_a["avg_total_time_s"] == pytest.approx(4.5)
        assert overall_b["avg_total_time_s"] == pytest.approx(2.515)

        comp = build_comparison_data(store, run_a, run_b)
        assert comp["warnings"] == []
        assert len(comp["by_bucket"]) == 2
        scanned_row = next(r for r in comp["by_bucket"] if r["bucket"] == "scanned_or_messy")
        assert scanned_row["f1_b"] == 1.0

        md = format_comparison_markdown(store, run_a, run_b)
        assert "# Parser Trade-off Comparison: `docling` vs. `gemini-pdf`" in md
        assert "## Overall Comparison" in md
        assert "## Comparison by Document Bucket" in md
        assert "## Comparison by Field Type" in md
        assert "## Comparison by Field" in md
        assert "scanned_or_messy" in md


def test_comparison_warns_on_mismatched_doc_count_and_model() -> None:
    with AnalyticsStore(":memory:") as store:
        run_a = store.create_run("docling", "gemini-2.5-flash", "data/curated", 3, run_id="ra")
        run_b = store.create_run("gemini-pdf", "gemini-2.5-pro", "data/curated", 5, run_id="rb")

        comp = build_comparison_data(store, run_a, run_b)
        assert len(comp["warnings"]) == 2
        assert "Document count differs" in comp["warnings"][0]
        assert "Model differs" in comp["warnings"][1]

        with pytest.raises(ValueError, match="Run not found"):
            build_comparison_data(store, run_a, "nonexistent")
