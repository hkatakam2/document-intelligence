"""Evaluation harness: normalization, per-field P/R/F1 scoring, and DuckDB reporting."""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from doc_intel.schema import CUAD_FIELD_MAP, ContractExtraction
from doc_intel.store import AnalyticsStore, FieldEvalScore

_LEGAL_SUFFIXES = {
    "inc",
    "incorporated",
    "llc",
    "llp",
    "corp",
    "corporation",
    "ltd",
    "limited",
    "plc",
    "co",
    "company",
    "lp",
}

_JURISDICTION_PREFIXES = (
    "the laws of the ",
    "laws of the ",
    "the laws of ",
    "laws of ",
    "commonwealth of ",
    "province of ",
    "republic of ",
    "state of ",
    "the ",
)

_DATE_FORMATS = (
    "%Y-%m-%d",
    "%m/%d/%Y",
    "%m/%d/%y",
    "%B %d, %Y",
    "%b %d, %Y",
    "%B %d %Y",
    "%b %d %Y",
    "%d %B %Y",
    "%d %B, %Y",
    "%d %b %Y",
    "%d %b, %Y",
)


def tokenize(text: str) -> list[str]:
    """Split text into lowercase alphanumeric tokens."""
    return re.findall(r"[a-z0-9]+", text.lower())


def token_f1(pred: str | None, ref: str | None) -> float | None:
    """Compute bag-of-tokens F1 overlap between two strings."""
    if not pred or not ref:
        return None
    pred_tokens = tokenize(pred)
    ref_tokens = tokenize(ref)
    if not pred_tokens or not ref_tokens:
        return None

    pred_counts = Counter(pred_tokens)
    ref_counts = Counter(ref_tokens)
    overlap = sum((pred_counts & ref_counts).values())
    if overlap == 0:
        return 0.0

    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return round(2 * precision * recall / (precision + recall), 4)


def best_span_overlap_f1(pred_quote: str | None, gt_spans: list[str]) -> float | None:
    """Return max token F1 between a predicted quote and any GT span (or joined spans)."""
    if not pred_quote or not gt_spans:
        return None
    candidates = [s for s in gt_spans if s and s.strip()]
    if not candidates:
        return None
    if len(candidates) > 1:
        candidates.append(" ".join(candidates))

    scores = [s for s in (token_f1(pred_quote, c) for c in candidates) if s is not None]
    return max(scores) if scores else None


def normalize_date(text: str | None) -> str | None:
    """Normalize diverse contract date strings into ISO YYYY-MM-DD when possible."""
    if not text:
        return None
    cleaned = text.strip()
    if not cleaned:
        return None

    # Repair OCR-split ordinals like "1s t" or "2n d" before stripping ordinal suffixes.
    cleaned = re.sub(
        r"\b(\d{1,2})\s*(?:s\s*t|n\s*d|r\s*d|t\s*h)\b",
        r"\1",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\b(?:on|dated|as\s+of|the)\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bday\s+of\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" \t\r\n.,;:")

    # Handle M/D/YY with explicit 19xx/20xx pivot (>= 70 -> 19xx, < 70 -> 20xx).
    slash_match = re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{2}|\d{4})", cleaned)
    if slash_match:
        month, day, year_str = slash_match.groups()
        year = int(year_str)
        if len(year_str) == 2:
            year = 1900 + year if year >= 70 else 2000 + year
        try:
            return datetime(year, int(month), int(day)).strftime("%Y-%m-%d")
        except ValueError:
            return None

    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(cleaned, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def _normalize_plain(text: str | None) -> str:
    if not text:
        return ""
    return " ".join(tokenize(text))


def normalize_jurisdiction(text: str | None) -> str:
    """Strip legal boilerplate and normalize jurisdiction names for comparison."""
    if not text:
        return ""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    changed = True
    while changed and cleaned:
        changed = False
        for prefix in _JURISDICTION_PREFIXES:
            if cleaned.startswith(prefix):
                cleaned = cleaned[len(prefix) :].strip()
                changed = True
                break
    return cleaned


def normalize_entity(text: str) -> str:
    """Normalize an organization/person name by stripping punctuation and legal suffixes."""
    tokens = tokenize(text)
    while tokens and tokens[-1] in _LEGAL_SUFFIXES:
        tokens.pop()
    return " ".join(t for t in tokens if t not in _LEGAL_SUFFIXES)


def _party_matches(pred_party: str, gt_party: str) -> bool:
    pn = normalize_entity(pred_party)
    gn = normalize_entity(gt_party)
    if not pn or not gn:
        return False
    if pn == gn:
        return True
    if len(pn) >= 3 and len(gn) >= 3 and (pn in gn or gn in pn):
        return True
    p_tokens = set(pn.split())
    g_tokens = set(gn.split())
    union = p_tokens | g_tokens
    if not union:
        return False
    return (len(p_tokens & g_tokens) / len(union)) >= 0.5


def _score_slot(
    *,
    run_id: str,
    filename: str,
    bucket: str | None,
    field_name: str,
    field_type: str,
    gt_present: bool,
    pred_present: bool,
    gt_value: str | None,
    pred_value: str | None,
    is_match: bool,
    span_overlap_f1: float | None,
) -> FieldEvalScore:
    if not gt_present and not pred_present:
        tp, fp, fn, tn = 0, 0, 0, 1
        exact_match = True
        error_type = "tn"
    elif not gt_present and pred_present:
        tp, fp, fn, tn = 0, 1, 0, 0
        exact_match = False
        error_type = "false_positive"
    elif gt_present and not pred_present:
        tp, fp, fn, tn = 0, 0, 1, 0
        exact_match = False
        error_type = "false_negative"
    elif is_match:
        tp, fp, fn, tn = 1, 0, 0, 0
        exact_match = True
        error_type = "tp"
    else:
        tp, fp, fn, tn = 0, 1, 1, 0
        exact_match = False
        error_type = "value_mismatch"

    return FieldEvalScore(
        run_id=run_id,
        filename=filename,
        bucket=bucket,
        field_name=field_name,
        field_type=field_type,
        gt_present=gt_present,
        pred_present=pred_present,
        gt_value=gt_value,
        pred_value=pred_value,
        exact_match=exact_match,
        span_overlap_f1=span_overlap_f1,
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        error_type=error_type,
    )


def evaluate_document(
    run_id: str,
    filename: str,
    bucket: str | None,
    extraction: ContractExtraction | None,
    gt_fields: dict[str, Any],
) -> list[FieldEvalScore]:
    """Score all 9 schema fields for a single document against CUAD ground truth."""
    scores: list[FieldEvalScore] = []

    for field_name, (_, field_type) in CUAD_FIELD_MAP.items():
        gt = gt_fields.get(field_name, {})

        if extraction is None:
            gt_present = bool(gt.get("present"))
            if field_name == "parties":
                gt_present = gt_present and bool(gt.get("values"))
            gt_display = _format_gt_display(field_name, field_type, gt, gt_present)
            scores.append(
                FieldEvalScore(
                    run_id=run_id,
                    filename=filename,
                    bucket=bucket,
                    field_name=field_name,
                    field_type=field_type,
                    gt_present=gt_present,
                    pred_present=False,
                    gt_value=gt_display,
                    pred_value=None,
                    exact_match=False,
                    span_overlap_f1=None,
                    tp=0,
                    fp=0,
                    fn=1 if gt_present else 0,
                    tn=0 if gt_present else 1,
                    error_type="extraction_failed",
                )
            )
            continue

        if field_type == "date":
            field = getattr(extraction, field_name)
            gt_present = bool(gt.get("present"))
            gt_values = [str(v).strip() for v in gt.get("values", []) if str(v).strip()]
            gt_answer_label = gt.get("answer_label")
            gt_display = gt_answer_label or (gt_values[0] if gt_values else None)

            pred_val = field.value.strip() if field.value and field.value.strip() else None
            pred_present = pred_val is not None

            is_match = False
            if gt_present and pred_present:
                pred_iso = normalize_date(pred_val)
                candidates = ([gt_answer_label] if gt_answer_label else []) + gt_values
                gt_isos = [iso for c in candidates if (iso := normalize_date(c)) is not None]
                if pred_iso is not None and gt_isos:
                    is_match = pred_iso in gt_isos
                elif pred_iso is None and not gt_isos:
                    norm_pred = _normalize_plain(pred_val)
                    is_match = any(
                        norm_pred == _normalize_plain(c) for c in candidates if c
                    )

            span_f1 = (
                best_span_overlap_f1(field.source_quote, gt_values)
                if (gt_present and pred_present)
                else None
            )
            scores.append(
                _score_slot(
                    run_id=run_id,
                    filename=filename,
                    bucket=bucket,
                    field_name=field_name,
                    field_type=field_type,
                    gt_present=gt_present,
                    pred_present=pred_present,
                    gt_value=gt_display,
                    pred_value=pred_val,
                    is_match=is_match,
                    span_overlap_f1=span_f1,
                )
            )

        elif field_name == "governing_law":
            field = extraction.governing_law
            gt_present = bool(gt.get("present"))
            gt_values = [str(v).strip() for v in gt.get("values", []) if str(v).strip()]
            gt_target = gt.get("answer_label") or (gt_values[0] if gt_values else None)

            pred_val = field.value.strip() if field.value and field.value.strip() else None
            pred_present = pred_val is not None

            is_match = False
            if gt_present and pred_present and gt_target:
                p_norm = normalize_jurisdiction(pred_val)
                g_norm = normalize_jurisdiction(gt_target)
                p_tokens = set(p_norm.split())
                g_tokens = set(g_norm.split())
                if p_norm and g_norm:
                    is_match = (
                        p_norm == g_norm
                        or (bool(p_tokens) and p_tokens <= g_tokens)
                        or (bool(g_tokens) and g_tokens <= p_tokens)
                    )

            span_f1 = (
                best_span_overlap_f1(field.source_quote, gt_values)
                if (gt_present and pred_present)
                else None
            )
            scores.append(
                _score_slot(
                    run_id=run_id,
                    filename=filename,
                    bucket=bucket,
                    field_name=field_name,
                    field_type=field_type,
                    gt_present=gt_present,
                    pred_present=pred_present,
                    gt_value=gt_target,
                    pred_value=pred_val,
                    is_match=is_match,
                    span_overlap_f1=span_f1,
                )
            )

        elif field_name == "parties":
            field = extraction.parties
            gt_values = [str(v).strip() for v in gt.get("values", []) if str(v).strip()]
            gt_present = bool(gt.get("present")) and len(gt_values) > 0
            pred_values = [v.strip() for v in field.values if v and v.strip()]
            pred_present = len(pred_values) > 0

            is_match = False
            span_f1: float | None = None
            if gt_present and pred_present:
                matched_pred = sum(
                    1
                    for p in pred_values
                    if any(_party_matches(p, g) for g in gt_values)
                )
                ratio = matched_pred / len(pred_values)
                is_match = matched_pred >= 1 and ratio >= 0.5
                span_f1 = round(ratio, 4)

            scores.append(
                _score_slot(
                    run_id=run_id,
                    filename=filename,
                    bucket=bucket,
                    field_name=field_name,
                    field_type=field_type,
                    gt_present=gt_present,
                    pred_present=pred_present,
                    gt_value=", ".join(gt_values) if gt_values else None,
                    pred_value=", ".join(pred_values) if pred_values else None,
                    is_match=is_match,
                    span_overlap_f1=span_f1,
                )
            )

        else:
            # Clause fields: binary presence + evidence span overlap F1
            field = getattr(extraction, field_name)
            gt_present = bool(gt.get("present"))
            pred_present = bool(field.present)
            gt_spans = [str(s).strip() for s in gt.get("spans", []) if str(s).strip()]

            is_match = gt_present and pred_present
            span_f1 = (
                best_span_overlap_f1(field.source_quote or field.summary, gt_spans)
                if (gt_present and pred_present)
                else None
            )
            scores.append(
                _score_slot(
                    run_id=run_id,
                    filename=filename,
                    bucket=bucket,
                    field_name=field_name,
                    field_type=field_type,
                    gt_present=gt_present,
                    pred_present=pred_present,
                    gt_value="present" if gt_present else "absent",
                    pred_value="present" if pred_present else "absent",
                    is_match=is_match,
                    span_overlap_f1=span_f1,
                )
            )

    return scores


def _format_gt_display(
    field_name: str, field_type: str, gt: dict[str, Any], gt_present: bool
) -> str | None:
    if field_type == "clause":
        return "present" if gt_present else "absent"
    if field_name == "parties":
        vals = [str(v).strip() for v in gt.get("values", []) if str(v).strip()]
        return ", ".join(vals) if vals else None
    vals = [str(v).strip() for v in gt.get("values", []) if str(v).strip()]
    return gt.get("answer_label") or (vals[0] if vals else None)


def load_ground_truth(gt_path: Path) -> dict[str, dict[str, Any]]:
    """Load ground_truth.jsonl keyed by contract filename."""
    if not gt_path.is_file():
        raise FileNotFoundError(f"Ground truth file not found: {gt_path}")
    records: dict[str, dict[str, Any]] = {}
    for line in gt_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        record = json.loads(line)
        records[record["filename"]] = record
    return records


def evaluate_run(
    store: AnalyticsStore, run_id: str, gt_path: Path
) -> list[FieldEvalScore]:
    """Score all extractions stored for run_id against ground_truth.jsonl and persist."""
    gt_by_file = load_ground_truth(gt_path)
    extraction_rows = store.get_extractions_for_run(run_id)
    if not extraction_rows:
        raise ValueError(f"No extractions found for run_id={run_id}")

    all_scores: list[FieldEvalScore] = []
    for row in extraction_rows:
        filename = row["filename"]
        if filename not in gt_by_file:
            raise KeyError(f"Filename missing from ground truth: {filename}")
        gt_record = gt_by_file[filename]
        bucket = row.get("bucket") or gt_record.get("bucket")
        extracted_json = row.get("extracted_json")
        extraction = (
            ContractExtraction.model_validate_json(extracted_json)
            if row.get("validation_status") in ("valid", "partial") and extracted_json
            else None
        )
        all_scores.extend(
            evaluate_document(
                run_id=run_id,
                filename=filename,
                bucket=bucket,
                extraction=extraction,
                gt_fields=gt_record["fields"],
            )
        )

    store.save_eval_scores(all_scores)
    return all_scores


def _fmt_metric(val: float | None) -> str:
    return f"{val:.3f}" if val is not None else "-"


def format_markdown_report(
    store: AnalyticsStore, run_id: str, error_limit: int = 10
) -> str:
    """Render a concise Markdown summary report from DuckDB tables for run_id."""
    summary = store.get_run_summary(run_id)
    if summary is None:
        raise ValueError(f"Run not found: {run_id}")

    type_rows = store.get_field_type_metrics(run_id)
    field_rows = store.get_field_metrics(run_id)
    bucket_rows = store.get_bucket_metrics(run_id)
    error_rows = store.get_error_breakdown(run_id, limit=error_limit)

    partial_count = summary.get("partial_count") or 0
    total_retries = summary.get("total_retries") or 0
    lines: list[str] = [
        f"# Evaluation Report: `{run_id}`",
        "",
        f"- **Parser:** `{summary['parser']}` | **Model:** `{summary['model']}`",
        (
            f"- **Documents:** {summary['valid_count']}/{summary['doc_count']} valid, "
            f"{partial_count} partial, {summary['failed_count']} failed ({total_retries} retries)"
        ),
        f"- **Latency:** parse `{summary['total_parse_time_s']:.2f}s`, extract `{summary['total_extract_time_s']:.2f}s`",
        f"- **Tokens / Cost:** {summary['total_input_tokens']:,} in / {summary['total_output_tokens']:,} out (`${summary['total_cost_usd']:.6f}`)",
    ]
    if summary.get("notes"):
        lines.append(f"- **Notes:** {summary['notes']}")

    lines.extend(
        [
            "",
            "## Metrics by Field Type",
            "",
            "| Field Type | Support | TP | FP | FN | TN | Precision | Recall | F1 | Avg Span F1 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in type_rows:
        lines.append(
            f"| {r['field_type']} | {r['support']} | {r['tp']} | {r['fp']} | {r['fn']} | {r['tn']} | "
            f"{_fmt_metric(r['precision'])} | {_fmt_metric(r['recall'])} | {_fmt_metric(r['f1'])} | {_fmt_metric(r['avg_span_f1'])} |"
        )

    lines.extend(
        [
            "",
            "## Metrics by Field",
            "",
            "| Field | Type | Support | TP | FP | FN | TN | Precision | Recall | F1 | Abstention | Avg Span F1 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in field_rows:
        lines.append(
            f"| `{r['field_name']}` | {r['field_type']} | {r['support']} | {r['tp']} | {r['fp']} | {r['fn']} | {r['tn']} | "
            f"{_fmt_metric(r['precision'])} | {_fmt_metric(r['recall'])} | {_fmt_metric(r['f1'])} | "
            f"{_fmt_metric(r['abstention_acc'])} | {_fmt_metric(r['avg_span_f1'])} |"
        )

    lines.extend(
        [
            "",
            "## Metrics by Document Bucket",
            "",
            "| Bucket | Docs | Precision | Recall | F1 | Avg Parse (s) | Avg Extract (s) | Cost ($) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in bucket_rows:
        lines.append(
            f"| `{r['bucket']}` | {r['doc_count']} | {_fmt_metric(r['precision'])} | "
            f"{_fmt_metric(r['recall'])} | {_fmt_metric(r['f1'])} | "
            f"{r['avg_parse_time_s'] or 0:.2f} | {r['avg_extract_time_s'] or 0:.2f} | "
            f"{r['total_cost_usd']:.6f} |"
        )

    if error_rows:
        lines.extend(
            [
                "",
                f"## Top Error Samples (limit={error_limit})",
                "",
                "| Filename | Field | Error Type | Ground Truth | Predicted |",
                "|---|---|---|---|---|",
            ]
        )
        for r in error_rows:
            gt_s = (r["gt_value"] or "-")[:60].replace("|", "\\|")
            pred_s = (r["pred_value"] or "-")[:60].replace("|", "\\|")
            lines.append(
                f"| `{r['filename'][:40]}` | `{r['field_name']}` | `{r['error_type']}` | {gt_s} | {pred_s} |"
            )

    val_rows = store.get_validation_summary(run_id)
    if val_rows:
        lines.extend(
            [
                "",
                "## Validation & Quarantine Summary",
                "",
                "| Filename | Status | Attempts | Details |",
                "|---|---|---:|---|",
            ]
        )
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
            details = details[:120].replace("|", "\\|")
            lines.append(
                f"| `{r['filename'][:40]}` | `{r['validation_status']}` | {r['attempts']} | {details} |"
            )

    return "\n".join(lines) + "\n"


def _compute_delta(val_a: float | None, val_b: float | None, digits: int = 4) -> float | None:
    if val_a is None or val_b is None:
        return None
    return round(val_b - val_a, digits)


def _fmt_delta(val: float | None, digits: int = 3, suffix: str = "") -> str:
    if val is None:
        return "-"
    sign = "+" if val > 0 else ""
    return f"{sign}{val:.{digits}f}{suffix}"


def build_comparison_data(
    store: AnalyticsStore, run_a_id: str, run_b_id: str
) -> dict[str, Any]:
    """Build structured side-by-side comparison data for two runs (run_b - run_a deltas)."""
    summary_a = store.get_run_summary(run_a_id)
    if summary_a is None:
        raise ValueError(f"Run not found: {run_a_id}")
    summary_b = store.get_run_summary(run_b_id)
    if summary_b is None:
        raise ValueError(f"Run not found: {run_b_id}")

    overall_a = store.get_run_overall_metrics(run_a_id)
    overall_b = store.get_run_overall_metrics(run_b_id)

    warnings: list[str] = []
    if summary_a["doc_count"] != summary_b["doc_count"]:
        warnings.append(
            f"Document count differs: {run_a_id} has {summary_a['doc_count']} docs vs. "
            f"{run_b_id} has {summary_b['doc_count']} docs."
        )
    if summary_a["model"] != summary_b["model"]:
        warnings.append(
            f"Model differs: {run_a_id} used `{summary_a['model']}` vs. "
            f"{run_b_id} used `{summary_b['model']}`."
        )

    bucket_a = {r["bucket"]: r for r in store.get_bucket_metrics(run_a_id)}
    bucket_b = {r["bucket"]: r for r in store.get_bucket_metrics(run_b_id)}
    preferred_buckets = ["scanned_or_messy", "short_digital", "medium_digital", "long_digital"]
    extra_buckets = sorted((set(bucket_a) | set(bucket_b)) - set(preferred_buckets))
    ordered_buckets = [b for b in preferred_buckets if b in bucket_a or b in bucket_b] + extra_buckets

    by_bucket: list[dict[str, Any]] = []
    for bucket in ordered_buckets:
        ra = bucket_a.get(bucket, {})
        rb = bucket_b.get(bucket, {})
        parse_a = ra.get("avg_parse_time_s")
        extract_a = ra.get("avg_extract_time_s")
        total_a = (
            round(float(parse_a or 0.0) + float(extract_a or 0.0), 3)
            if (parse_a is not None or extract_a is not None)
            else None
        )
        parse_b = rb.get("avg_parse_time_s")
        extract_b = rb.get("avg_extract_time_s")
        total_b = (
            round(float(parse_b or 0.0) + float(extract_b or 0.0), 3)
            if (parse_b is not None or extract_b is not None)
            else None
        )
        by_bucket.append(
            {
                "bucket": bucket,
                "docs_a": ra.get("doc_count", 0),
                "docs_b": rb.get("doc_count", 0),
                "precision_a": ra.get("precision"),
                "precision_b": rb.get("precision"),
                "recall_a": ra.get("recall"),
                "recall_b": rb.get("recall"),
                "f1_a": ra.get("f1"),
                "f1_b": rb.get("f1"),
                "delta_f1": _compute_delta(ra.get("f1"), rb.get("f1")),
                "avg_total_time_a": total_a,
                "avg_total_time_b": total_b,
                "delta_time_s": _compute_delta(total_a, total_b, digits=3),
                "cost_a": ra.get("total_cost_usd", 0.0),
                "cost_b": rb.get("total_cost_usd", 0.0),
            }
        )

    type_a = {r["field_type"]: r for r in store.get_field_type_metrics(run_a_id)}
    type_b = {r["field_type"]: r for r in store.get_field_type_metrics(run_b_id)}
    ordered_types = ["date", "entity", "clause"] + sorted(
        (set(type_a) | set(type_b)) - {"date", "entity", "clause"}
    )
    by_field_type: list[dict[str, Any]] = []
    for ftype in ordered_types:
        if ftype not in type_a and ftype not in type_b:
            continue
        ra = type_a.get(ftype, {})
        rb = type_b.get(ftype, {})
        by_field_type.append(
            {
                "field_type": ftype,
                "precision_a": ra.get("precision"),
                "precision_b": rb.get("precision"),
                "recall_a": ra.get("recall"),
                "recall_b": rb.get("recall"),
                "f1_a": ra.get("f1"),
                "f1_b": rb.get("f1"),
                "delta_f1": _compute_delta(ra.get("f1"), rb.get("f1")),
            }
        )

    field_a = {r["field_name"]: r for r in store.get_field_metrics(run_a_id)}
    field_b = {r["field_name"]: r for r in store.get_field_metrics(run_b_id)}
    ordered_fields = [f for f in CUAD_FIELD_MAP if f in field_a or f in field_b] + sorted(
        (set(field_a) | set(field_b)) - set(CUAD_FIELD_MAP)
    )
    by_field: list[dict[str, Any]] = []
    for fname in ordered_fields:
        ra = field_a.get(fname, {})
        rb = field_b.get(fname, {})
        ftype = ra.get("field_type") or rb.get("field_type") or ""
        by_field.append(
            {
                "field_name": fname,
                "field_type": ftype,
                "precision_a": ra.get("precision"),
                "precision_b": rb.get("precision"),
                "recall_a": ra.get("recall"),
                "recall_b": rb.get("recall"),
                "f1_a": ra.get("f1"),
                "f1_b": rb.get("f1"),
                "delta_f1": _compute_delta(ra.get("f1"), rb.get("f1")),
            }
        )

    return {
        "run_a": {"summary": summary_a, "overall": overall_a},
        "run_b": {"summary": summary_b, "overall": overall_b},
        "warnings": warnings,
        "by_bucket": by_bucket,
        "by_field_type": by_field_type,
        "by_field": by_field,
    }


def format_comparison_markdown(
    store: AnalyticsStore, run_a_id: str, run_b_id: str
) -> str:
    """Render a side-by-side Markdown comparison report for two runs."""
    data = build_comparison_data(store, run_a_id, run_b_id)
    sa = data["run_a"]["summary"]
    oa = data["run_a"]["overall"]
    sb = data["run_b"]["summary"]
    ob = data["run_b"]["overall"]

    label_a = f"{sa['parser']} ({run_a_id})"
    label_b = f"{sb['parser']} ({run_b_id})"

    lines: list[str] = [
        f"# Parser Trade-off Comparison: `{sa['parser']}` vs. `{sb['parser']}`",
        "",
        f"- **Run A:** `{run_a_id}` (`parser={sa['parser']}`, `model={sa['model']}`, docs=`{sa['valid_count']}/{sa['doc_count']}`)",
        f"- **Run B:** `{run_b_id}` (`parser={sb['parser']}`, `model={sb['model']}`, docs=`{sb['valid_count']}/{sb['doc_count']}`)",
    ]
    for w in data["warnings"]:
        lines.append(f"- **Warning:** {w}")

    lines.extend(
        [
            "",
            "## Overall Comparison",
            "",
            f"| Metric | {label_a} | {label_b} | Δ (B - A) |",
            "|---|---:|---:|---:|",
            f"| Valid / Total Docs | {sa['valid_count']}/{sa['doc_count']} | {sb['valid_count']}/{sb['doc_count']} | - |",
            f"| Micro Precision | {_fmt_metric(oa.get('precision'))} | {_fmt_metric(ob.get('precision'))} | {_fmt_delta(_compute_delta(oa.get('precision'), ob.get('precision')))} |",
            f"| Micro Recall | {_fmt_metric(oa.get('recall'))} | {_fmt_metric(ob.get('recall'))} | {_fmt_delta(_compute_delta(oa.get('recall'), ob.get('recall')))} |",
            f"| Micro F1 | {_fmt_metric(oa.get('f1'))} | {_fmt_metric(ob.get('f1'))} | {_fmt_delta(_compute_delta(oa.get('f1'), ob.get('f1')))} |",
            f"| Avg Span F1 | {_fmt_metric(oa.get('avg_span_f1'))} | {_fmt_metric(ob.get('avg_span_f1'))} | {_fmt_delta(_compute_delta(oa.get('avg_span_f1'), ob.get('avg_span_f1')))} |",
            f"| Avg Parse Latency (s) | {_fmt_metric(oa.get('avg_parse_time_s'))} | {_fmt_metric(ob.get('avg_parse_time_s'))} | {_fmt_delta(_compute_delta(oa.get('avg_parse_time_s'), ob.get('avg_parse_time_s'), 3), suffix='s')} |",
            f"| Avg Extract Latency (s) | {_fmt_metric(oa.get('avg_extract_time_s'))} | {_fmt_metric(ob.get('avg_extract_time_s'))} | {_fmt_delta(_compute_delta(oa.get('avg_extract_time_s'), ob.get('avg_extract_time_s'), 3), suffix='s')} |",
            f"| Avg Total Latency / Doc (s) | {_fmt_metric(oa.get('avg_total_time_s'))} | {_fmt_metric(ob.get('avg_total_time_s'))} | {_fmt_delta(_compute_delta(oa.get('avg_total_time_s'), ob.get('avg_total_time_s'), 3), suffix='s')} |",
            f"| Total Input Tokens | {sa['total_input_tokens']:,} | {sb['total_input_tokens']:,} | {sb['total_input_tokens'] - sa['total_input_tokens']:+,} |",
            f"| Total Output Tokens | {sa['total_output_tokens']:,} | {sb['total_output_tokens']:,} | {sb['total_output_tokens'] - sa['total_output_tokens']:+,} |",
            f"| Total Cost (USD) | ${sa['total_cost_usd']:.6f} | ${sb['total_cost_usd']:.6f} | {_fmt_delta(_compute_delta(sa['total_cost_usd'], sb['total_cost_usd'], 6), digits=6)} |",
            "",
            "## Comparison by Document Bucket",
            "",
            f"| Bucket | Docs (A/B) | F1 ({sa['parser']}) | F1 ({sb['parser']}) | Δ F1 | Avg Total s ({sa['parser']}) | Avg Total s ({sb['parser']}) | Cost ({sa['parser']}) | Cost ({sb['parser']}) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in data["by_bucket"]:
        t_a = f"{r['avg_total_time_a']:.2f}" if r["avg_total_time_a"] is not None else "-"
        t_b = f"{r['avg_total_time_b']:.2f}" if r["avg_total_time_b"] is not None else "-"
        lines.append(
            f"| `{r['bucket']}` | {r['docs_a']}/{r['docs_b']} | "
            f"{_fmt_metric(r['f1_a'])} | {_fmt_metric(r['f1_b'])} | {_fmt_delta(r['delta_f1'])} | "
            f"{t_a} | {t_b} | ${r['cost_a']:.6f} | ${r['cost_b']:.6f} |"
        )

    lines.extend(
        [
            "",
            "## Comparison by Field Type",
            "",
            f"| Field Type | P ({sa['parser']}) | P ({sb['parser']}) | R ({sa['parser']}) | R ({sb['parser']}) | F1 ({sa['parser']}) | F1 ({sb['parser']}) | Δ F1 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in data["by_field_type"]:
        lines.append(
            f"| {r['field_type']} | {_fmt_metric(r['precision_a'])} | {_fmt_metric(r['precision_b'])} | "
            f"{_fmt_metric(r['recall_a'])} | {_fmt_metric(r['recall_b'])} | "
            f"{_fmt_metric(r['f1_a'])} | {_fmt_metric(r['f1_b'])} | {_fmt_delta(r['delta_f1'])} |"
        )

    lines.extend(
        [
            "",
            "## Comparison by Field",
            "",
            f"| Field | Type | F1 ({sa['parser']}) | F1 ({sb['parser']}) | Δ F1 |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for r in data["by_field"]:
        lines.append(
            f"| `{r['field_name']}` | {r['field_type']} | "
            f"{_fmt_metric(r['f1_a'])} | {_fmt_metric(r['f1_b'])} | {_fmt_delta(r['delta_f1'])} |"
        )

    return "\n".join(lines) + "\n"
