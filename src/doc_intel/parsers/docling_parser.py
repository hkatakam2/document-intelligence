"""Local PDF-to-Markdown parser backed by Docling."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from doc_intel.parsers.base import ParsedDocument


class DoclingParser:
    """Parse PDFs locally into Markdown using Docling's DocumentConverter."""

    name: str = "docling"

    def __init__(self) -> None:
        self._converter: Any | None = None

    def _get_converter(self) -> Any:
        if self._converter is None:
            from docling.document_converter import DocumentConverter

            self._converter = DocumentConverter()
        return self._converter

    def parse(self, pdf_path: Path) -> ParsedDocument:
        """Parse a PDF file into Markdown and return timing/page metadata."""
        path = Path(pdf_path)
        if not path.is_file():
            raise FileNotFoundError(f"PDF not found: {path}")

        converter = self._get_converter()
        start = time.perf_counter()
        result = converter.convert(str(path))
        markdown = result.document.export_to_markdown()
        elapsed = round(time.perf_counter() - start, 3)

        pages = getattr(result.document, "pages", None)
        page_count = len(pages) if pages is not None else 0

        return ParsedDocument(
            filename=path.name,
            parser_name=self.name,
            markdown=markdown,
            page_count=page_count,
            parse_time_s=elapsed,
            char_count=len(markdown),
        )
