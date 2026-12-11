"""Base parser protocol and parsed document model."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, ConfigDict


class ParsedDocument(BaseModel):
    """Normalized text output produced by a document parser."""

    model_config = ConfigDict(extra="forbid")

    filename: str
    parser_name: str
    markdown: str
    page_count: int
    parse_time_s: float
    char_count: int
    pdf_path: str | None = None


class DocumentParser(Protocol):
    """Shared interface for document parsers (e.g., Docling, LlamaParse)."""

    name: str

    def parse(self, pdf_path: Path) -> ParsedDocument:
        """Convert a PDF file into normalized Markdown and metadata."""
        ...
