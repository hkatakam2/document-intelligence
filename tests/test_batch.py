"""Tests for the batch runner with mocked parser and extractor."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from doc_intel.batch import run_batch
from doc_intel.evaluator import format_markdown_report
from doc_intel.extractor import ContractExtractor
from doc_intel.parsers.base import ParsedDocument
from doc_intel.schema import ClauseField, ContractExtraction, PartiesField, ScalarField
from doc_intel.store import AnalyticsStore


class _FakeParser:
    name = "fake-docling"

    def parse(self, pdf_path: Path) -> ParsedDocument:
        if "fail" in pdf_path.name:
            raise RuntimeError("corrupt PDF")
        return ParsedDocument(
            filename=pdf_path.name,
            parser_name=self.name,
            markdown="Contract dated January 15, 2020 between Acme Corp. and Beta LLC under State of California law.",
            page_count=2,
            parse_time_s=0.25,
            char_count=65,
        )


def _make_fake_client():
    extraction = ContractExtraction(
        agreement_date=ScalarField(value="2020-01-15", source_quote="January 15, 2020"),
        effective_date=ScalarField(value="2020-01-15", source_quote="January 15, 2020"),
        expiration_date=ScalarField(value=None, source_quote=None),
        parties=PartiesField(values=["Acme Corp.", "Beta LLC"], source_quote="Acme Corp. and Beta LLC"),
        governing_law=ScalarField(value="California", source_quote="California"),
        renewal_term=ClauseField(present=False, summary=None, source_quote=None),
        non_compete=ClauseField(present=False, summary=None, source_quote=None),
        cap_on_liability=ClauseField(present=False, summary=None, source_quote=None),
        uncapped_liability=ClauseField(present=False, summary=None, source_quote=None),
    )

    class _Models:
        def generate_content(self, **kwargs):
            return SimpleNamespace(
                parsed=extraction,
                text=None,
                usage_metadata=SimpleNamespace(prompt_token_count=500, candidates_token_count=120),
            )

    return SimpleNamespace(models=_Models())


def test_run_batch_persists_valid_and_failed_docs_and_generates_report(tmp_path: Path) -> None:
    curated_dir = tmp_path / "data" / "curated"
    pdfs_dir = curated_dir / "pdfs"
    pdfs_dir.mkdir(parents=True)
    (pdfs_dir / "good.pdf").write_bytes(b"%PDF-1.4")
    (pdfs_dir / "fail.pdf").write_bytes(b"%PDF-1.4")

    manifest = {
        "documents": [
            {"filename": "good.pdf", "bucket": "short_digital", "contract_type": "Agency"},
            {"filename": "fail.pdf", "bucket": "scanned_or_messy", "contract_type": "License"},
        ]
    }
    (curated_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    gt_row_good = {
        "filename": "good.pdf",
        "bucket": "short_digital",
        "contract_type": "Agency",
        "fields": {
            "agreement_date": {"present": True, "values": ["January 15, 2020"], "answer_label": "1/15/20"},
            "effective_date": {"present": True, "values": ["January 15, 2020"], "answer_label": "1/15/20"},
            "expiration_date": {"present": False, "values": [], "answer_label": None},
            "parties": {"present": True, "values": ["Acme Corp.", "Beta LLC"]},
            "governing_law": {"present": True, "values": ["California"], "answer_label": "California"},
            "renewal_term": {"present": False, "spans": []},
            "non_compete": {"present": False, "spans": []},
            "cap_on_liability": {"present": False, "spans": []},
            "uncapped_liability": {"present": False, "spans": []},
        },
    }
    gt_row_fail = {
        "filename": "fail.pdf",
        "bucket": "scanned_or_messy",
        "contract_type": "License",
        "fields": {
            "agreement_date": {"present": True, "values": ["March 1, 2021"], "answer_label": "3/1/21"},
            "effective_date": {"present": False, "values": [], "answer_label": None},
            "expiration_date": {"present": False, "values": [], "answer_label": None},
            "parties": {"present": False, "values": []},
            "governing_law": {"present": False, "values": [], "answer_label": None},
            "renewal_term": {"present": False, "spans": []},
            "non_compete": {"present": False, "spans": []},
            "cap_on_liability": {"present": False, "spans": []},
            "uncapped_liability": {"present": False, "spans": []},
        },
    }
    (curated_dir / "ground_truth.jsonl").write_text(
        json.dumps(gt_row_good) + "\n" + json.dumps(gt_row_fail) + "\n",
        encoding="utf-8",
    )

    db_path = tmp_path / "analytics.duckdb"
    out_dir = tmp_path / "outputs" / "runs"
    progress_events: list[tuple[int, int, str, str]] = []

    run_id = run_batch(
        data_dir=tmp_path / "data",
        db_path=db_path,
        parser=_FakeParser(),
        extractor=ContractExtractor(model="gemini-2.5-flash", client=_make_fake_client()),
        save_json=True,
        output_dir=out_dir,
        notes="test-batch",
        on_progress=lambda i, n, fn, st: progress_events.append((i, n, fn, st)),
    )

    assert len(progress_events) == 2
    assert progress_events[0][3] == "valid"
    assert progress_events[1][3].startswith("failed:")
    assert (out_dir / run_id / "good.json").is_file()
    assert not (out_dir / run_id / "fail.json").exists()

    with AnalyticsStore(db_path) as store:
        summary = store.get_run_summary(run_id)
        assert summary is not None
        assert summary["valid_count"] == 1
        assert summary["failed_count"] == 1
        assert summary["notes"] == "test-batch"

        report_md = format_markdown_report(store, run_id, error_limit=5)
        assert f"# Evaluation Report: `{run_id}`" in report_md
        assert "## Metrics by Field Type" in report_md
        assert "## Metrics by Document Bucket" in report_md
        assert "fail.pdf" in report_md
