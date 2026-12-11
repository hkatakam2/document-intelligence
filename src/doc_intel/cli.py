"""Typer CLI for the Document Intelligence Pipeline."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from doc_intel.batch import run_batch as execute_batch
from doc_intel.dataset import prepare_curated_dataset
from doc_intel.evaluator import (
    build_comparison_data,
    evaluate_run,
    format_comparison_markdown,
    format_markdown_report,
)
from doc_intel.extractor import ContractExtractor
from doc_intel.parsers import SUPPORTED_PARSERS, get_parser
from doc_intel.parsers.docling_parser import DoclingParser
from doc_intel.schema import CUAD_FIELD_MAP
from doc_intel.store import AnalyticsStore
from doc_intel.tracing import (
    configure_tracing,
    flush_tracing,
    set_span_attributes,
    trace_span,
)

load_dotenv(override=True)

app = typer.Typer(
    name="doc-intel",
    help="Document Intelligence Pipeline: PDF -> Validated JSON on CUAD contracts.",
    no_args_is_help=True,
)
console = Console()


@app.command("prepare-data")
def prepare_data(
    count: int = typer.Option(20, "--count", help="Number of contracts to curate."),
    data_dir: Path = typer.Option(Path("data"), "--data-dir", help="Base data directory."),
) -> None:
    """Download CUAD v1, profile PDFs, and build a stratified curated subset."""
    console.print(f"[bold]Preparing curated CUAD subset (target={count})...[/bold]")
    manifest = prepare_curated_dataset(data_dir=data_dir, count=count)

    bucket_table = Table(title="Curated Dataset Bucket Distribution")
    bucket_table.add_column("Bucket", style="cyan")
    bucket_table.add_column("Count", justify="right", style="green")
    for bucket, bcount in manifest["bucket_counts"].items():
        bucket_table.add_row(bucket, str(bcount))
    console.print(bucket_table)

    field_table = Table(title="Ground-Truth Positive Label Coverage")
    field_table.add_column("Schema Field", style="cyan")
    field_table.add_column("CUAD Column", style="white")
    field_table.add_column("Type", style="magenta")
    field_table.add_column("Positive Docs", justify="right", style="green")
    total = manifest["selected_count"]
    for field_key, (cuad_col, field_type) in CUAD_FIELD_MAP.items():
        pos = manifest["field_positive_counts"].get(field_key, 0)
        field_table.add_row(field_key, cuad_col, field_type, f"{pos}/{total}")
    console.print(field_table)

    console.print(
        f"[green]Done.[/green] Curated {total} PDFs from {manifest['total_profiled_pdfs']} profiled CUAD contracts.\n"
        f"Manifest: {data_dir / 'curated' / 'manifest.json'}\n"
        f"Ground truth: {data_dir / 'curated' / 'ground_truth.jsonl'}"
    )


@app.command("parse")
def parse_pdf(
    pdf_path: Path = typer.Argument(..., help="Path to the input PDF file."),
    output: Optional[Path] = typer.Option(
        None, "--output", "-o", help="Optional output path to save extracted Markdown."
    ),
) -> None:
    """Parse a PDF into Markdown with Docling without calling an LLM."""
    if not pdf_path.is_file():
        console.print(f"[red]Error:[/red] File not found: {pdf_path}")
        raise typer.Exit(code=1)

    parser = DoclingParser()
    parsed = parser.parse(pdf_path)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(parsed.markdown, encoding="utf-8")
        console.print(f"[green]Saved Markdown:[/green] {output}")

    console.print(
        f"[bold]Parsed:[/bold] {parsed.filename} | "
        f"Pages: {parsed.page_count} | "
        f"Chars: {parsed.char_count:,} | "
        f"Time: {parsed.parse_time_s:.2f}s"
    )
    preview = parsed.markdown[:600].strip()
    console.print("\n[dim]--- Markdown Preview (first 600 chars) ---[/dim]")
    console.print(preview)


def _resolve_parser(parser_name: str):
    try:
        return get_parser(parser_name)
    except ValueError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command("extract")
def extract_pdf(
    pdf_path: Path = typer.Argument(..., help="Path to the input PDF file."),
    parser_name: str = typer.Option(
        "docling",
        "--parser",
        "-p",
        help=f"Document parser backend ({', '.join(SUPPORTED_PARSERS)}).",
    ),
    model: str = typer.Option(
        os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        "--model",
        "-m",
        help="Gemini model supporting Structured Outputs.",
    ),
    output: Optional[Path] = typer.Option(
        None,
        "--output",
        "-o",
        help="Output JSON path (defaults to outputs/<pdf_stem>.json).",
    ),
    max_retries: int = typer.Option(
        1,
        "--max-retries",
        min=0,
        help="Maximum validation-feedback retries on semantic/grounding errors.",
    ),
    trace: bool = typer.Option(
        False,
        "--trace/--no-trace",
        help="Emit OpenTelemetry spans to local Arize Phoenix (or PHOENIX_COLLECTOR_ENDPOINT).",
    ),
) -> None:
    """Parse a PDF and extract validated JSON via Gemini Structured Outputs."""
    if not pdf_path.is_file():
        console.print(f"[red]Error:[/red] File not found: {pdf_path}")
        raise typer.Exit(code=1)

    if not os.getenv("GEMINI_API_KEY"):
        console.print(
            "[red]Error:[/red] GEMINI_API_KEY is not set. "
            "Copy .env.example to .env and add your GEMINI_API_KEY before running extract."
        )
        raise typer.Exit(code=1)

    parser = _resolve_parser(parser_name)
    out_path = output or Path("outputs") / f"{pdf_path.stem}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    configure_tracing(enabled=trace)
    try:
        with trace_span(
            "document_pipeline",
            kind="CHAIN",
            attributes={
                "doc.filename": pdf_path.name,
                "doc.parser": parser.name,
                "llm.model_name": model,
            },
        ) as doc_span:
            with trace_span(
                "parse",
                kind="TOOL",
                attributes={"doc.filename": pdf_path.name, "doc.parser": parser.name},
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

            extractor = ContractExtractor(model=model, max_retries=max_retries)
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
    finally:
        flush_tracing()

    out_path.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")

    table = Table(title=f"Extraction Summary: {pdf_path.name}")
    table.add_column("Field", style="cyan")
    table.add_column("Extracted Value / Presence", style="green")
    table.add_column("Source Quote", style="dim", max_width=60)

    ext = result.extraction
    scalar_fields = [
        ("agreement_date", ext.agreement_date),
        ("effective_date", ext.effective_date),
        ("expiration_date", ext.expiration_date),
        ("governing_law", ext.governing_law),
    ]
    for name, f in scalar_fields:
        val = f.value if f.value is not None else "null"
        quote = (f.source_quote or "-")[:100]
        table.add_row(name, val, quote)

    parties_val = ", ".join(ext.parties.values) if ext.parties.values else "[]"
    table.add_row("parties", parties_val, (ext.parties.source_quote or "-")[:100])

    clause_fields = [
        ("renewal_term", ext.renewal_term),
        ("non_compete", ext.non_compete),
        ("cap_on_liability", ext.cap_on_liability),
        ("uncapped_liability", ext.uncapped_liability),
    ]
    for name, c in clause_fields:
        status = f"present={c.present}" + (f" | {c.summary}" if c.summary else "")
        table.add_row(name, status[:80], (c.source_quote or "-")[:100])

    console.print(table)
    if result.validation_errors:
        err_table = Table(title="Quarantined Validation Errors")
        err_table.add_column("Field", style="magenta")
        err_table.add_column("Rule", style="yellow")
        err_table.add_column("Message")
        for err in result.validation_errors:
            err_table.add_row(err.field, err.rule, err.message)
        console.print(err_table)

    meta = result.metadata
    status_style = "green" if result.validation_status == "valid" else "yellow"
    console.print(
        f"[green]Saved JSON:[/green] {out_path}\n"
        f"Status: [{status_style}]{result.validation_status}[/{status_style}] "
        f"(attempts={meta.attempts}) | Model: {meta.model} | Parse: {meta.parse_time_s:.2f}s | "
        f"Extract: {meta.extract_time_s:.2f}s | "
        f"Tokens: {meta.input_tokens} in / {meta.output_tokens} out | "
        f"Est. Cost: ${meta.estimated_cost_usd:.6f}"
        + (" [yellow](truncated)[/yellow]" if meta.truncated else "")
    )


def _fmt_score(val: float | None) -> str:
    return f"{val:.3f}" if val is not None else "-"


def _render_report(store: AnalyticsStore, run_id: str, error_limit: int = 10) -> None:
    summary = store.get_run_summary(run_id)
    if summary is None:
        console.print(f"[red]Error:[/red] Run not found: {run_id}")
        raise typer.Exit(code=1)

    overview = Table(title=f"Run Overview: {run_id}")
    overview.add_column("Metric", style="cyan")
    overview.add_column("Value", style="green")
    overview.add_row("Parser / Model", f"{summary['parser']} / {summary['model']}")
    partial_count = summary.get("partial_count") or 0
    total_retries = summary.get("total_retries") or 0
    overview.add_row(
        "Documents",
        (
            f"{summary['valid_count']}/{summary['doc_count']} valid, "
            f"{partial_count} partial, {summary['failed_count']} failed "
            f"({total_retries} retries)"
        ),
    )
    overview.add_row(
        "Total Latency",
        f"parse={summary['total_parse_time_s']:.2f}s | extract={summary['total_extract_time_s']:.2f}s",
    )
    overview.add_row(
        "Tokens / Cost",
        f"{summary['total_input_tokens']:,} in / {summary['total_output_tokens']:,} out | ${summary['total_cost_usd']:.6f}",
    )
    if summary.get("notes"):
        overview.add_row("Notes", str(summary["notes"]))
    console.print(overview)

    type_rows = store.get_field_type_metrics(run_id)
    type_table = Table(title="Metrics by Field Type")
    for col, just in [
        ("Field Type", "left"),
        ("Support", "right"),
        ("TP", "right"),
        ("FP", "right"),
        ("FN", "right"),
        ("TN", "right"),
        ("Precision", "right"),
        ("Recall", "right"),
        ("F1", "right"),
        ("Avg Span F1", "right"),
    ]:
        type_table.add_column(col, justify=just)
    for r in type_rows:
        type_table.add_row(
            str(r["field_type"]),
            str(r["support"]),
            str(r["tp"]),
            str(r["fp"]),
            str(r["fn"]),
            str(r["tn"]),
            _fmt_score(r["precision"]),
            _fmt_score(r["recall"]),
            _fmt_score(r["f1"]),
            _fmt_score(r["avg_span_f1"]),
        )
    console.print(type_table)

    field_rows = store.get_field_metrics(run_id)
    field_table = Table(title="Metrics by Field")
    for col, just in [
        ("Field", "left"),
        ("Type", "left"),
        ("Support", "right"),
        ("TP", "right"),
        ("FP", "right"),
        ("FN", "right"),
        ("TN", "right"),
        ("Precision", "right"),
        ("Recall", "right"),
        ("F1", "right"),
        ("Abstention", "right"),
        ("Span F1", "right"),
    ]:
        field_table.add_column(col, justify=just)
    for r in field_rows:
        field_table.add_row(
            str(r["field_name"]),
            str(r["field_type"]),
            str(r["support"]),
            str(r["tp"]),
            str(r["fp"]),
            str(r["fn"]),
            str(r["tn"]),
            _fmt_score(r["precision"]),
            _fmt_score(r["recall"]),
            _fmt_score(r["f1"]),
            _fmt_score(r["abstention_acc"]),
            _fmt_score(r["avg_span_f1"]),
        )
    console.print(field_table)

    bucket_rows = store.get_bucket_metrics(run_id)
    bucket_table = Table(title="Metrics by Document Bucket")
    for col, just in [
        ("Bucket", "left"),
        ("Docs", "right"),
        ("Precision", "right"),
        ("Recall", "right"),
        ("F1", "right"),
        ("Avg Parse (s)", "right"),
        ("Avg Extract (s)", "right"),
        ("Cost ($)", "right"),
    ]:
        bucket_table.add_column(col, justify=just)
    for r in bucket_rows:
        bucket_table.add_row(
            str(r["bucket"]),
            str(r["doc_count"]),
            _fmt_score(r["precision"]),
            _fmt_score(r["recall"]),
            _fmt_score(r["f1"]),
            f"{r['avg_parse_time_s'] or 0:.2f}",
            f"{r['avg_extract_time_s'] or 0:.2f}",
            f"{r['total_cost_usd']:.6f}",
        )
    console.print(bucket_table)

    error_rows = store.get_error_breakdown(run_id, limit=error_limit)
    if error_rows:
        err_table = Table(title=f"Top Error Samples (limit={error_limit})")
        err_table.add_column("Filename", style="cyan", max_width=34)
        err_table.add_column("Field", style="magenta")
        err_table.add_column("Error Type", style="yellow")
        err_table.add_column("Ground Truth", max_width=36)
        err_table.add_column("Predicted", max_width=36)
        for r in error_rows:
            err_table.add_row(
                str(r["filename"])[:34],
                str(r["field_name"]),
                str(r["error_type"]),
                str(r["gt_value"] or "-")[:60],
                str(r["pred_value"] or "-")[:60],
            )
        console.print(err_table)

    val_rows = store.get_validation_summary(run_id)
    if val_rows:
        val_table = Table(title="Validation & Quarantine Summary")
        val_table.add_column("Filename", style="cyan", max_width=34)
        val_table.add_column("Status", style="yellow")
        val_table.add_column("Attempts", justify="right")
        val_table.add_column("Details", max_width=70)
        for r in val_rows:
            details = "-"
            if r.get("error_message"):
                details = str(r["error_message"])
            elif r.get("validation_errors_json"):
                parsed_errs = json.loads(r["validation_errors_json"])
                details = "; ".join(
                    f"{e.get('field')} [{e.get('rule')}]: {e.get('message')}"
                    for e in parsed_errs
                )
            val_table.add_row(
                str(r["filename"])[:34],
                str(r["validation_status"]),
                str(r["attempts"]),
                details[:120],
            )
        console.print(val_table)


@app.command("run-batch")
def run_batch_cmd(
    data_dir: Path = typer.Option(Path("data"), "--data-dir", help="Base data directory."),
    db: Path = typer.Option(
        Path("data/analytics.duckdb"), "--db", help="DuckDB analytics database path."
    ),
    parser_name: str = typer.Option(
        "docling",
        "--parser",
        "-p",
        help=f"Document parser backend ({', '.join(SUPPORTED_PARSERS)}).",
    ),
    model: str = typer.Option(
        os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        "--model",
        "-m",
        help="Gemini model supporting Structured Outputs.",
    ),
    limit: Optional[int] = typer.Option(
        None, "--limit", help="Optional limit on number of curated documents to process."
    ),
    notes: Optional[str] = typer.Option(
        None, "--notes", help="Optional notes attached to the run record."
    ),
    save_json: bool = typer.Option(
        True, "--save-json/--no-save-json", help="Save per-document JSON files under outputs/runs/<run_id>."
    ),
    max_retries: int = typer.Option(
        1,
        "--max-retries",
        min=0,
        help="Maximum validation-feedback retries on semantic/grounding errors.",
    ),
    trace: bool = typer.Option(
        False,
        "--trace/--no-trace",
        help="Emit OpenTelemetry spans to local Arize Phoenix (or PHOENIX_COLLECTOR_ENDPOINT).",
    ),
) -> None:
    """Run batch extraction over curated CUAD contracts, store in DuckDB, and evaluate."""
    if not os.getenv("GEMINI_API_KEY"):
        console.print(
            "[red]Error:[/red] GEMINI_API_KEY is not set. "
            "Copy .env.example to .env and add your GEMINI_API_KEY before running run-batch."
        )
        raise typer.Exit(code=1)

    parser = _resolve_parser(parser_name)
    extractor = ContractExtractor(model=model, max_retries=max_retries)

    def _on_progress(idx: int, total: int, filename: str, status: str) -> None:
        if status == "valid":
            style = "green"
        elif status.startswith("partial"):
            style = "yellow"
        else:
            style = "red"
        console.print(f"[{idx}/{total}] {filename} -> [{style}]{status}[/{style}]")

    configure_tracing(enabled=trace)
    try:
        run_id = execute_batch(
            data_dir=data_dir,
            db_path=db,
            parser=parser,
            extractor=extractor,
            limit=limit,
            save_json=save_json,
            notes=notes,
            on_progress=_on_progress,
        )
    finally:
        flush_tracing()
    console.print(f"\n[bold green]Completed run:[/bold green] {run_id}\n")

    with AnalyticsStore(db) as store:
        _render_report(store, run_id)


@app.command("evaluate")
def evaluate_cmd(
    run_id: Optional[str] = typer.Option(
        None, "--run-id", help="Run ID to evaluate (defaults to latest run)."
    ),
    data_dir: Path = typer.Option(Path("data"), "--data-dir", help="Base data directory."),
    db: Path = typer.Option(
        Path("data/analytics.duckdb"), "--db", help="DuckDB analytics database path."
    ),
) -> None:
    """Re-score stored extractions for a run against CUAD ground truth."""
    gt_path = data_dir / "curated" / "ground_truth.jsonl"
    with AnalyticsStore(db) as store:
        target_id = run_id or store.get_latest_run_id()
        if not target_id:
            console.print("[red]Error:[/red] No runs found in DuckDB.")
            raise typer.Exit(code=1)
        evaluate_run(store, target_id, gt_path)
        _render_report(store, target_id)


@app.command("report")
def report_cmd(
    run_id: Optional[str] = typer.Option(
        None, "--run-id", help="Run ID to inspect (defaults to latest run)."
    ),
    db: Path = typer.Option(
        Path("data/analytics.duckdb"), "--db", help="DuckDB analytics database path."
    ),
    errors: int = typer.Option(
        10, "--errors", help="Maximum number of error samples to display."
    ),
    markdown_out: Optional[Path] = typer.Option(
        None, "--markdown-out", help="Optional path to write a Markdown evaluation report."
    ),
) -> None:
    """Display DuckDB precision/recall/cost tables and optional Markdown report for a run."""
    with AnalyticsStore(db) as store:
        target_id = run_id or store.get_latest_run_id()
        if not target_id:
            console.print("[red]Error:[/red] No runs found in DuckDB.")
            raise typer.Exit(code=1)
        _render_report(store, target_id, error_limit=errors)
        if markdown_out is not None:
            md = format_markdown_report(store, target_id, error_limit=errors)
            markdown_out.parent.mkdir(parents=True, exist_ok=True)
            markdown_out.write_text(md, encoding="utf-8")
            console.print(f"[green]Saved Markdown report:[/green] {markdown_out}")


def _fmt_delta_rich(val: float | None, digits: int = 3, suffix: str = "") -> str:
    if val is None:
        return "-"
    sign = "+" if val > 0 else ""
    return f"{sign}{val:.{digits}f}{suffix}"


def _delta_f1(val_a: float | None, val_b: float | None, digits: int = 3) -> str:
    if val_a is None or val_b is None:
        return "-"
    return _fmt_delta_rich(round(val_b - val_a, digits), digits=digits)


@app.command("runs")
def list_runs_cmd(
    db: Path = typer.Option(
        Path("data/analytics.duckdb"), "--db", help="DuckDB analytics database path."
    ),
) -> None:
    """List all batch runs stored in DuckDB."""
    with AnalyticsStore(db) as store:
        runs = store.list_runs()

    if not runs:
        console.print("[yellow]No runs found in DuckDB.[/yellow]")
        return

    table = Table(title="Batch Runs in DuckDB")
    table.add_column("Run ID", style="cyan")
    table.add_column("Parser", style="magenta")
    table.add_column("Model", style="white")
    table.add_column("Valid/Partial/Total", justify="right", style="green")
    table.add_column("Retries", justify="right")
    table.add_column("Parse (s)", justify="right")
    table.add_column("Extract (s)", justify="right")
    table.add_column("In/Out Tokens", justify="right")
    table.add_column("Cost ($)", justify="right")
    table.add_column("Notes", style="dim")

    for r in runs:
        partial = r.get("partial_count") or 0
        retries = r.get("total_retries") or 0
        table.add_row(
            str(r["run_id"]),
            str(r["parser"]),
            str(r["model"]),
            f"{r['valid_count']}/{partial}/{r['doc_count']}",
            str(retries),
            f"{r['total_parse_time_s']:.2f}",
            f"{r['total_extract_time_s']:.2f}",
            f"{r['total_input_tokens']:,} / {r['total_output_tokens']:,}",
            f"{r['total_cost_usd']:.6f}",
            str(r["notes"] or "-"),
        )
    console.print(table)


@app.command("compare")
def compare_cmd(
    run_a: Optional[str] = typer.Option(
        None, "--run-a", help="Baseline Run ID (defaults to latest 'docling' run)."
    ),
    run_b: Optional[str] = typer.Option(
        None, "--run-b", help="Comparison Run ID (defaults to latest 'gemini-pdf' run)."
    ),
    db: Path = typer.Option(
        Path("data/analytics.duckdb"), "--db", help="DuckDB analytics database path."
    ),
    markdown_out: Optional[Path] = typer.Option(
        None, "--markdown-out", help="Optional path to write a Markdown comparison report."
    ),
) -> None:
    """Compare two DuckDB runs side-by-side (accuracy, latency, tokens, and cost)."""
    with AnalyticsStore(db) as store:
        target_a = run_a or store.get_latest_run_id_by_parser("docling")
        target_b = run_b or store.get_latest_run_id_by_parser("gemini-pdf")

        if not target_a:
            console.print(
                "[red]Error:[/red] Run A not specified and no 'docling' run found in DuckDB."
            )
            raise typer.Exit(code=1)
        if not target_b:
            console.print(
                "[red]Error:[/red] Run B not specified and no 'gemini-pdf' run found in DuckDB."
            )
            raise typer.Exit(code=1)

        try:
            data = build_comparison_data(store, target_a, target_b)
        except ValueError as exc:
            console.print(f"[red]Error:[/red] {exc}")
            raise typer.Exit(code=1) from exc

        sa = data["run_a"]["summary"]
        oa = data["run_a"]["overall"]
        sb = data["run_b"]["summary"]
        ob = data["run_b"]["overall"]

        for w in data["warnings"]:
            console.print(f"[yellow]Warning:[/yellow] {w}")

        overall_table = Table(
            title=f"Parser Trade-off Study: {sa['parser']} vs. {sb['parser']}"
        )
        overall_table.add_column("Metric", style="cyan")
        overall_table.add_column(f"{sa['parser']} ({target_a})", justify="right")
        overall_table.add_column(f"{sb['parser']} ({target_b})", justify="right")
        overall_table.add_column("Δ (B - A)", justify="right", style="magenta")

        overall_table.add_row(
            "Valid / Total Docs",
            f"{sa['valid_count']}/{sa['doc_count']}",
            f"{sb['valid_count']}/{sb['doc_count']}",
            "-",
        )
        overall_table.add_row(
            "Micro Precision",
            _fmt_score(oa.get("precision")),
            _fmt_score(ob.get("precision")),
            _delta_f1(oa.get("precision"), ob.get("precision")),
        )
        overall_table.add_row(
            "Micro Recall",
            _fmt_score(oa.get("recall")),
            _fmt_score(ob.get("recall")),
            _delta_f1(oa.get("recall"), ob.get("recall")),
        )
        overall_table.add_row(
            "Micro F1",
            _fmt_score(oa.get("f1")),
            _fmt_score(ob.get("f1")),
            _delta_f1(oa.get("f1"), ob.get("f1")),
        )
        overall_table.add_row(
            "Avg Span F1",
            _fmt_score(oa.get("avg_span_f1")),
            _fmt_score(ob.get("avg_span_f1")),
            _delta_f1(oa.get("avg_span_f1"), ob.get("avg_span_f1")),
        )
        overall_table.add_row(
            "Avg Parse Latency (s)",
            _fmt_score(oa.get("avg_parse_time_s")),
            _fmt_score(ob.get("avg_parse_time_s")),
            _delta_f1(oa.get("avg_parse_time_s"), ob.get("avg_parse_time_s")),
        )
        overall_table.add_row(
            "Avg Extract Latency (s)",
            _fmt_score(oa.get("avg_extract_time_s")),
            _fmt_score(ob.get("avg_extract_time_s")),
            _delta_f1(oa.get("avg_extract_time_s"), ob.get("avg_extract_time_s")),
        )
        overall_table.add_row(
            "Avg Total Latency / Doc (s)",
            _fmt_score(oa.get("avg_total_time_s")),
            _fmt_score(ob.get("avg_total_time_s")),
            _delta_f1(oa.get("avg_total_time_s"), ob.get("avg_total_time_s")),
        )
        overall_table.add_row(
            "Total Input Tokens",
            f"{sa['total_input_tokens']:,}",
            f"{sb['total_input_tokens']:,}",
            f"{sb['total_input_tokens'] - sa['total_input_tokens']:+,}",
        )
        overall_table.add_row(
            "Total Output Tokens",
            f"{sa['total_output_tokens']:,}",
            f"{sb['total_output_tokens']:,}",
            f"{sb['total_output_tokens'] - sa['total_output_tokens']:+,}",
        )
        overall_table.add_row(
            "Total Cost (USD)",
            f"${sa['total_cost_usd']:.6f}",
            f"${sb['total_cost_usd']:.6f}",
            _fmt_delta_rich(
                round(sb["total_cost_usd"] - sa["total_cost_usd"], 6), digits=6
            ),
        )
        console.print(overall_table)

        bucket_table = Table(title="Comparison by Document Bucket")
        bucket_table.add_column("Bucket", style="cyan")
        bucket_table.add_column("Docs (A/B)", justify="right")
        bucket_table.add_column(f"F1 ({sa['parser']})", justify="right")
        bucket_table.add_column(f"F1 ({sb['parser']})", justify="right")
        bucket_table.add_column("Δ F1", justify="right", style="magenta")
        bucket_table.add_column(f"Avg s ({sa['parser']})", justify="right")
        bucket_table.add_column(f"Avg s ({sb['parser']})", justify="right")
        for r in data["by_bucket"]:
            t_a = f"{r['avg_total_time_a']:.2f}" if r["avg_total_time_a"] is not None else "-"
            t_b = f"{r['avg_total_time_b']:.2f}" if r["avg_total_time_b"] is not None else "-"
            bucket_table.add_row(
                str(r["bucket"]),
                f"{r['docs_a']}/{r['docs_b']}",
                _fmt_score(r["f1_a"]),
                _fmt_score(r["f1_b"]),
                _fmt_delta_rich(r["delta_f1"]),
                t_a,
                t_b,
            )
        console.print(bucket_table)

        type_table = Table(title="Comparison by Field Type")
        type_table.add_column("Field Type", style="cyan")
        type_table.add_column(f"P ({sa['parser']})", justify="right")
        type_table.add_column(f"P ({sb['parser']})", justify="right")
        type_table.add_column(f"R ({sa['parser']})", justify="right")
        type_table.add_column(f"R ({sb['parser']})", justify="right")
        type_table.add_column(f"F1 ({sa['parser']})", justify="right")
        type_table.add_column(f"F1 ({sb['parser']})", justify="right")
        type_table.add_column("Δ F1", justify="right", style="magenta")
        for r in data["by_field_type"]:
            type_table.add_row(
                str(r["field_type"]),
                _fmt_score(r["precision_a"]),
                _fmt_score(r["precision_b"]),
                _fmt_score(r["recall_a"]),
                _fmt_score(r["recall_b"]),
                _fmt_score(r["f1_a"]),
                _fmt_score(r["f1_b"]),
                _fmt_delta_rich(r["delta_f1"]),
            )
        console.print(type_table)

        field_table = Table(title="Comparison by Field")
        field_table.add_column("Field", style="cyan")
        field_table.add_column("Type", style="dim")
        field_table.add_column(f"F1 ({sa['parser']})", justify="right")
        field_table.add_column(f"F1 ({sb['parser']})", justify="right")
        field_table.add_column("Δ F1", justify="right", style="magenta")
        for r in data["by_field"]:
            field_table.add_row(
                str(r["field_name"]),
                str(r["field_type"]),
                _fmt_score(r["f1_a"]),
                _fmt_score(r["f1_b"]),
                _fmt_delta_rich(r["delta_f1"]),
            )
        console.print(field_table)

        if markdown_out is not None:
            md = format_comparison_markdown(store, target_a, target_b)
            markdown_out.parent.mkdir(parents=True, exist_ok=True)
            markdown_out.write_text(md, encoding="utf-8")
            console.print(f"[green]Saved Markdown comparison:[/green] {markdown_out}")


@app.command("serve")
def serve_cmd(
    host: str = typer.Option("0.0.0.0", "--host", help="Bind host for the FastAPI server."),
    port: int = typer.Option(8000, "--port", help="Bind port for the FastAPI server."),
    reload: bool = typer.Option(
        False, "--reload/--no-reload", help="Enable auto-reload for local development."
    ),
) -> None:
    """Start the FastAPI HTTP service (Swagger UI at /docs)."""
    import uvicorn

    console.print(f"[bold]Starting doc-intel API[/bold] on http://{host}:{port} (docs: /docs)")
    uvicorn.run("doc_intel.api:app", host=host, port=port, reload=reload)


if __name__ == "__main__":
    app()
