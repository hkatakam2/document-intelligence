"""Native multimodal PDF pass-through parser for Gemini."""

from __future__ import annotations

import time
from pathlib import Path

from pypdf import PdfReader

from doc_intel.parsers.base import ParsedDocument

MAX_INLINE_PDF_BYTES = 20 * 1024 * 1024  # 20 MB inline limit for Gemini API


class GeminiPdfParser:
    """Pass raw PDF files directly to Gemini's native multimodal PDF input."""

    name: str = "gemini-pdf"

    def parse(self, pdf_path: Path) -> ParsedDocument:
        """Validate the PDF file, count pages, and return a PDF-backed ParsedDocument."""
        path = Path(pdf_path)
        if not path.is_file():
            raise FileNotFoundError(f"PDF not found: {path}")

        size_bytes = path.stat().st_size
        if size_bytes > MAX_INLINE_PDF_BYTES:
            raise ValueError(
                f"PDF exceeds {MAX_INLINE_PDF_BYTES // (1024 * 1024)} MB inline limit: "
                f"{path.name} ({size_bytes} bytes)"
            )

        start = time.perf_counter()
        reader = PdfReader(str(path))
        page_count = len(reader.pages)
        elapsed = round(time.perf_counter() - start, 3)

        return ParsedDocument(
            filename=path.name,
            parser_name=self.name,
            markdown="",
            page_count=page_count,
            parse_time_s=elapsed,
            char_count=0,
            pdf_path=str(path),
        )
