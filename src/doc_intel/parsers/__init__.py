"""Document parser abstractions and implementations."""

from doc_intel.parsers.base import DocumentParser, ParsedDocument
from doc_intel.parsers.docling_parser import DoclingParser
from doc_intel.parsers.gemini_pdf_parser import GeminiPdfParser

SUPPORTED_PARSERS = ("docling", "gemini-pdf")


def get_parser(name: str) -> DocumentParser:
    """Instantiate a DocumentParser by its CLI/config name."""
    normalized = name.strip().lower()
    if normalized == "docling":
        return DoclingParser()
    if normalized == "gemini-pdf":
        return GeminiPdfParser()
    supported = ", ".join(SUPPORTED_PARSERS)
    raise ValueError(f"Unknown parser '{name}'. Supported parsers: {supported}")


__all__ = [
    "DocumentParser",
    "ParsedDocument",
    "DoclingParser",
    "GeminiPdfParser",
    "SUPPORTED_PARSERS",
    "get_parser",
]
