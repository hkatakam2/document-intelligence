"""Batch pipeline runner: parse, extract, validate, store in DuckDB, and evaluate."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from doc_intel.evaluator import evaluate_run
from doc_intel.extractor import ContractExtractor
from doc_intel.parsers.base import DocumentParser
from doc_intel.store import AnalyticsStore
from doc_intel.tracing import set_span_attributes, trace_span


def run_batch(
    data_dir: Path,
    db_path: Path,
    parser: DocumentParser,
    extractor: ContractExtractor,
    limit: int | None = None,
    save_json: bool = True,
    output_dir: Path = Path("outputs/runs"),
    notes: str | None = None,
    on_progress: Callable[[int, int, str, str], None] | None = None,
) -> str:
    """Run parse -> extract -> DuckDB persistence -> evaluation over curated CUAD PDFs."""
    curated_dir = Path(data_dir) / "curated"
    manifest_path = curated_dir / "manifest.json"
    gt_path = curated_dir / "ground_truth.jsonl"
    pdfs_dir = curated_dir / "pdfs"

    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}. Run `doc-intel prepare-data` first."
        )
    if not gt_path.is_file():
        raise FileNotFoundError(
            f"Ground truth not found: {gt_path}. Run `doc-intel prepare-data` first."
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    documents: list[dict] = manifest.get("documents", [])
    if limit is not None:
        documents = documents[:limit]
    if not documents:
        raise ValueError(f"No documents selected in manifest: {manifest_path}")

    parser_name = getattr(parser, "name", parser.__class__.__name__)
    model_name = extractor.model
    total = len(documents)

    with AnalyticsStore(db_path) as store:
        run_id = store.create_run(
            parser=parser_name,
            model=model_name,
            dataset_path=str(curated_dir),
            doc_count=total,
            notes=notes,
        )

        run_json_dir = Path(output_dir) / run_id
        if save_json:
            run_json_dir.mkdir(parents=True, exist_ok=True)

        for idx, doc_meta in enumerate(documents, start=1):
            filename = doc_meta["filename"]
            bucket = doc_meta.get("bucket")
            contract_type = doc_meta.get("contract_type")
            pdf_path = pdfs_dir / filename

            with trace_span(
                "document_pipeline",
                kind="CHAIN",
                attributes={
                    "run.id": run_id,
                    "doc.filename": filename,
                    "doc.bucket": bucket,
                    "doc.contract_type": contract_type,
                    "doc.parser": parser_name,
                    "llm.model_name": model_name,
                },
            ) as doc_span:
                try:
                    with trace_span(
                        "parse",
                        kind="TOOL",
                        attributes={
                            "doc.filename": filename,
                            "doc.parser": parser_name,
                        },
                    ) as parse_span:
                        parsed = parser.parse(pdf_path)
                        set_span_attributes(
                            parse_span,
                            {
                                "doc.page_count": parsed.page_count,
                                "doc.char_count": parsed.char_count,
                                "parse.latency_s": parsed.parse_time_s,
                            },
                        )

                    result = extractor.extract(parsed)
                    store.save_extraction(
                        run_id=run_id,
                        filename=filename,
                        bucket=bucket,
                        contract_type=contract_type,
                        parser=parser_name,
                        model=model_name,
                        result=result,
                    )
                    if save_json:
                        out_file = run_json_dir / f"{Path(filename).stem}.json"
                        out_file.write_text(
                            result.model_dump_json(indent=2) + "\n",
                            encoding="utf-8",
                        )

                    set_span_attributes(
                        doc_span,
                        {
                            "validation.status": result.validation_status,
                            "validation.attempts": result.metadata.attempts,
                            "validation.error_count": len(result.validation_errors),
                            "llm.cost_usd": result.metadata.estimated_cost_usd,
                        },
                    )
                    if result.validation_status == "partial":
                        status = f"partial ({len(result.validation_errors)} quarantined)"
                    else:
                        status = result.validation_status
                except Exception as exc:
                    store.save_extraction(
                        run_id=run_id,
                        filename=filename,
                        bucket=bucket,
                        contract_type=contract_type,
                        parser=parser_name,
                        model=model_name,
                        result=None,
                        error_message=str(exc),
                    )
                    set_span_attributes(
                        doc_span,
                        {
                            "validation.status": "failed",
                            "validation.error": str(exc),
                        },
                    )
                    status = f"failed: {exc}"

            if on_progress is not None:
                on_progress(idx, total, filename, status)

        store.finalize_run(run_id)
        evaluate_run(store, run_id, gt_path)

    return run_id
