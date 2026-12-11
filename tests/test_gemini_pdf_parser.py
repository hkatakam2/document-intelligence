"""Tests for GeminiPdfParser and parser factory."""

from __future__ import annotations

from pathlib import Path

import pytest
from pypdf import PdfWriter

from doc_intel.parsers import SUPPORTED_PARSERS, DoclingParser, GeminiPdfParser, get_parser
from doc_intel.parsers.gemini_pdf_parser import MAX_INLINE_PDF_BYTES


def _write_sample_pdf(path: Path, pages: int = 2) -> Path:
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=612, height=792)
    with path.open("wb") as f:
        writer.write(f)
    return path


def test_gemini_pdf_parser_reads_page_count_and_sets_pdf_path(tmp_path: Path) -> None:
    pdf_path = _write_sample_pdf(tmp_path / "contract.pdf", pages=2)
    parser = GeminiPdfParser()

    parsed = parser.parse(pdf_path)

    assert parsed.filename == "contract.pdf"
    assert parsed.parser_name == "gemini-pdf"
    assert parsed.page_count == 2
    assert parsed.markdown == ""
    assert parsed.char_count == 0
    assert parsed.pdf_path == str(pdf_path)
    assert parsed.parse_time_s >= 0.0


def test_gemini_pdf_parser_missing_file_raises(tmp_path: Path) -> None:
    parser = GeminiPdfParser()
    with pytest.raises(FileNotFoundError, match="PDF not found"):
        parser.parse(tmp_path / "missing.pdf")


def test_gemini_pdf_parser_rejects_oversized_pdf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pdf_path = _write_sample_pdf(tmp_path / "big.pdf", pages=1)
    monkeypatch.setattr(
        "doc_intel.parsers.gemini_pdf_parser.MAX_INLINE_PDF_BYTES",
        10,
    )
    parser = GeminiPdfParser()
    with pytest.raises(ValueError, match="inline limit"):
        parser.parse(pdf_path)
    assert MAX_INLINE_PDF_BYTES > 10


def test_get_parser_factory() -> None:
    assert "docling" in SUPPORTED_PARSERS
    assert "gemini-pdf" in SUPPORTED_PARSERS
    assert isinstance(get_parser("docling"), DoclingParser)
    assert isinstance(get_parser("gemini-pdf"), GeminiPdfParser)

    with pytest.raises(ValueError, match="Unknown parser"):
        get_parser("llamaparse")
