"""CUAD dataset download, PDF profiling, and stratified subset curation."""

from __future__ import annotations

import ast
import csv
import json
import shutil
import unicodedata
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from pypdf import PdfReader

from doc_intel.schema import CUAD_FIELD_MAP

CUAD_ZIP_URL = "https://zenodo.org/records/4595826/files/CUAD_v1.zip?download=1"
BUCKETS = ("scanned_or_messy", "short_digital", "medium_digital", "long_digital")


@dataclass(frozen=True)
class ProfiledContract:
    """Profiled metadata for a single CUAD contract PDF."""

    filename: str
    pdf_path: Path
    contract_type: str
    page_count: int
    chars_per_page: float
    file_size_kb: float
    bucket: str
    positive_field_count: int
    ground_truth: dict[str, Any]


def parse_cuad_list(raw_value: str | None) -> list[str]:
    """Parse a CUAD CSV cell (often a stringified Python list) into clean strings."""
    if raw_value is None:
        return []
    text = raw_value.strip()
    if not text or text in ("[]", "['']", '[""]'):
        return []
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()]
        except (ValueError, SyntaxError):
            pass
    return [text]


def classify_pdf_bucket(page_count: int, chars_per_page: float) -> str:
    """Classify a PDF into one of the four length/quality curation buckets."""
    if chars_per_page < 200:
        return "scanned_or_messy"
    if page_count <= 8:
        return "short_digital"
    if page_count <= 25:
        return "medium_digital"
    return "long_digital"


def profile_pdf(pdf_path: Path, sample_pages: int = 5) -> tuple[int, float]:
    """Return (page_count, avg_chars_per_sampled_page) using pypdf."""
    reader = PdfReader(str(pdf_path))
    page_count = len(reader.pages)
    if page_count == 0:
        return 0, 0.0

    pages_to_check = min(page_count, sample_pages)
    total_chars = 0
    for idx in range(pages_to_check):
        try:
            text = reader.pages[idx].extract_text() or ""
        except Exception:
            text = ""
        total_chars += len(text.strip())
    return page_count, round(total_chars / pages_to_check, 1)


def build_column_lookup(fieldnames: list[str] | None) -> dict[str, str]:
    """Map lowercase column names to exact CSV header names."""
    if not fieldnames:
        return {}
    return {name.strip().lower(): name for name in fieldnames}


def extract_ground_truth_record(
    row: dict[str, str], col_lookup: dict[str, str]
) -> tuple[dict[str, Any], int]:
    """Extract normalized 9-field ground truth and count positive fields for one CSV row."""
    fields: dict[str, Any] = {}
    positive_count = 0

    for field_key, (cuad_col, field_type) in CUAD_FIELD_MAP.items():
        actual_col = col_lookup.get(cuad_col.lower())
        spans = parse_cuad_list(row.get(actual_col) if actual_col else None)

        answer_col = col_lookup.get(f"{cuad_col}-answer".lower())
        raw_answer = (row.get(answer_col) or "").strip() if answer_col else ""

        is_present = len(spans) > 0 or raw_answer.lower() in {"yes", "true"}
        if is_present:
            positive_count += 1

        if field_type == "clause":
            fields[field_key] = {
                "present": is_present,
                "spans": spans,
                "answer_label": raw_answer or None,
            }
        elif field_key == "parties":
            fields[field_key] = {
                "present": is_present,
                "values": spans,
            }
        else:
            fields[field_key] = {
                "present": is_present,
                "values": spans,
                "answer_label": raw_answer or None,
            }

    return fields, positive_count


def download_cuad(raw_dir: Path, url: str = CUAD_ZIP_URL) -> Path:
    """Download CUAD_v1.zip to raw_dir if not already present, and extract it."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / "CUAD_v1.zip"
    extract_dir = raw_dir / "CUAD_v1"

    if not zip_path.exists():
        tmp_path = raw_dir / "CUAD_v1.zip.part"
        with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as resp:
            resp.raise_for_status()
            with tmp_path.open("wb") as f:
                for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                    f.write(chunk)
        tmp_path.replace(zip_path)

    master_csv = _find_master_csv(extract_dir)
    pdf_root = _find_pdf_root(extract_dir)
    if master_csv is None or pdf_root is None:
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.namelist():
                norm = member.lstrip("/")
                if norm.startswith("CUAD_v1/"):
                    rel = norm[len("CUAD_v1/") :]
                else:
                    rel = norm
                if not rel:
                    continue
                if rel == "master_clauses.csv" or rel.startswith("full_contract_pdf/"):
                    target = extract_dir / rel
                    if member.endswith("/"):
                        target.mkdir(parents=True, exist_ok=True)
                    else:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with zf.open(member) as src, target.open("wb") as dst:
                            shutil.copyfileobj(src, dst)

    return extract_dir


def _find_master_csv(root: Path) -> Path | None:
    if not root.exists():
        return None
    direct = root / "master_clauses.csv"
    if direct.is_file():
        return direct
    for p in root.rglob("master_clauses.csv"):
        if p.is_file():
            return p
    return None


def _find_pdf_root(root: Path) -> Path | None:
    if not root.exists():
        return None
    direct = root / "full_contract_pdf"
    if direct.is_dir():
        return direct
    for p in root.rglob("full_contract_pdf"):
        if p.is_dir():
            return p
    return None


def _normalize_filename_key(name: str) -> str:
    """Normalize case, unicode form, and punctuation characters (&/' -> _) for CUAD lookup."""
    norm = unicodedata.normalize("NFC", name).strip().lower()
    return norm.replace("&", "_").replace("'", "_")


def _index_pdfs(pdf_root: Path) -> dict[str, Path]:
    """Index PDFs case-insensitively by basename, stem, and punctuation-normalized name."""
    index: dict[str, Path] = {}
    pdf_files = sorted(
        p for p in pdf_root.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf"
    )
    for pdf_path in pdf_files:
        index[pdf_path.name] = pdf_path
        index[pdf_path.name.lower()] = pdf_path
        index.setdefault(_normalize_filename_key(pdf_path.name), pdf_path)
        index.setdefault(pdf_path.stem.lower(), pdf_path)
    return index


def _interleave_by_richness(items: list[ProfiledContract]) -> list[ProfiledContract]:
    """Order contracts so sparse and dense label profiles are interleaved evenly."""
    ordered = sorted(
        items,
        key=lambda p: (p.positive_field_count, p.contract_type, p.page_count, p.filename),
    )
    result: list[ProfiledContract] = []
    left, right = 0, len(ordered) - 1
    while left <= right:
        if left == right:
            result.append(ordered[left])
        else:
            result.append(ordered[right])
            result.append(ordered[left])
        left += 1
        right -= 1
    return result


def _select_stratified(
    profiles: list[ProfiledContract], count: int
) -> list[ProfiledContract]:
    """Deterministically pick `count` contracts balanced across buckets, types, and label mix."""
    by_bucket: dict[str, list[ProfiledContract]] = {b: [] for b in BUCKETS}
    for p in profiles:
        by_bucket[p.bucket].append(p)

    for b in BUCKETS:
        by_bucket[b] = _interleave_by_richness(by_bucket[b])

    selected: list[ProfiledContract] = []
    selected_names: set[str] = set()
    used_types_per_bucket: dict[str, set[str]] = defaultdict(set)

    base_quota = count // len(BUCKETS)
    remainder = count % len(BUCKETS)

    def pick_from_bucket(bucket: str, limit: int) -> None:
        pool = [p for p in by_bucket[bucket] if p.filename not in selected_names]
        # Pass 1: maximize distinct contract types
        for p in pool:
            if len([x for x in selected if x.bucket == bucket]) >= limit:
                break
            if p.contract_type not in used_types_per_bucket[bucket]:
                selected.append(p)
                selected_names.add(p.filename)
                used_types_per_bucket[bucket].add(p.contract_type)
        # Pass 2: fill remaining quota in this bucket
        for p in pool:
            if len([x for x in selected if x.bucket == bucket]) >= limit:
                break
            if p.filename not in selected_names:
                selected.append(p)
                selected_names.add(p.filename)

    for idx, bucket in enumerate(BUCKETS):
        quota = base_quota + (1 if idx < remainder else 0)
        pick_from_bucket(bucket, quota)

    # Backfill proportionally if any bucket had fewer than its quota
    if len(selected) < count:
        remaining_pool = [
            p
            for b in BUCKETS
            for p in by_bucket[b]
            if p.filename not in selected_names
        ]
        # Prefer diverse contract types across remaining candidates
        remaining_pool.sort(
            key=lambda p: (
                sum(1 for s in selected if s.contract_type == p.contract_type),
                sum(1 for s in selected if s.bucket == p.bucket),
                -p.positive_field_count,
                p.filename,
            )
        )
        for p in remaining_pool:
            if len(selected) >= count:
                break
            selected.append(p)
            selected_names.add(p.filename)

    return selected


def prepare_curated_dataset(
    data_dir: Path = Path("data"),
    count: int = 20,
) -> dict[str, Any]:
    """Download CUAD, profile PDFs, curate `count` contracts, and write manifest + ground truth."""
    raw_dir = data_dir / "raw"
    curated_dir = data_dir / "curated"
    curated_pdfs_dir = curated_dir / "pdfs"

    extract_dir = download_cuad(raw_dir)
    master_csv = _find_master_csv(extract_dir)
    pdf_root = _find_pdf_root(extract_dir)
    if master_csv is None or pdf_root is None:
        raise FileNotFoundError(
            f"Could not find master_clauses.csv and full_contract_pdf under {extract_dir}"
        )

    pdf_index = _index_pdfs(pdf_root)
    profiles: list[ProfiledContract] = []

    with master_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        col_lookup = build_column_lookup(list(reader.fieldnames or []))
        filename_col = col_lookup.get("filename", "Filename")

        for row in reader:
            raw_name = (row.get(filename_col) or "").strip()
            if not raw_name:
                continue
            basename = Path(raw_name).name
            pdf_path = (
                pdf_index.get(basename)
                or pdf_index.get(basename.lower())
                or pdf_index.get(_normalize_filename_key(basename))
                or pdf_index.get(Path(basename).stem.lower())
            )
            if pdf_path is None or not pdf_path.is_file():
                continue

            try:
                page_count, chars_per_page = profile_pdf(pdf_path)
            except Exception:
                continue

            if page_count == 0:
                continue

            # CUAD stores PDFs under full_contract_pdf/<Part_I..>/<ContractType>/<file>.pdf
            rel_parts = pdf_path.relative_to(pdf_root).parts
            contract_type = rel_parts[-2] if len(rel_parts) >= 2 else "Unknown"

            fields, positive_count = extract_ground_truth_record(row, col_lookup)
            bucket = classify_pdf_bucket(page_count, chars_per_page)
            file_size_kb = round(pdf_path.stat().st_size / 1024, 1)

            profiles.append(
                ProfiledContract(
                    filename=pdf_path.name,
                    pdf_path=pdf_path,
                    contract_type=contract_type,
                    page_count=page_count,
                    chars_per_page=chars_per_page,
                    file_size_kb=file_size_kb,
                    bucket=bucket,
                    positive_field_count=positive_count,
                    ground_truth=fields,
                )
            )

    selected = _select_stratified(profiles, count=count)

    # Write curated PDFs, manifest.json, and ground_truth.jsonl cleanly
    if curated_pdfs_dir.exists():
        shutil.rmtree(curated_pdfs_dir)
    curated_pdfs_dir.mkdir(parents=True, exist_ok=True)

    manifest_docs: list[dict[str, Any]] = []
    gt_lines: list[str] = []
    bucket_counts: Counter[str] = Counter()
    field_positive_counts: Counter[str] = Counter()

    for item in selected:
        shutil.copy2(item.pdf_path, curated_pdfs_dir / item.filename)
        bucket_counts[item.bucket] += 1
        for k, val in item.ground_truth.items():
            if val.get("present"):
                field_positive_counts[k] += 1

        manifest_docs.append(
            {
                "filename": item.filename,
                "bucket": item.bucket,
                "contract_type": item.contract_type,
                "page_count": item.page_count,
                "chars_per_page": item.chars_per_page,
                "file_size_kb": item.file_size_kb,
                "positive_field_count": item.positive_field_count,
            }
        )
        gt_lines.append(
            json.dumps(
                {
                    "filename": item.filename,
                    "bucket": item.bucket,
                    "contract_type": item.contract_type,
                    "fields": item.ground_truth,
                },
                ensure_ascii=False,
            )
        )

    manifest = {
        "total_profiled_pdfs": len(profiles),
        "selected_count": len(selected),
        "bucket_counts": {b: bucket_counts.get(b, 0) for b in BUCKETS},
        "field_positive_counts": {
            k: field_positive_counts.get(k, 0) for k in CUAD_FIELD_MAP
        },
        "documents": manifest_docs,
    }

    (curated_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (curated_dir / "ground_truth.jsonl").write_text(
        "\n".join(gt_lines) + ("\n" if gt_lines else ""),
        encoding="utf-8",
    )

    return manifest
