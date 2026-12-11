"""Google Gemini Structured Outputs extractor with validation retry and quarantine."""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types
from pydantic import ValidationError

from doc_intel.parsers.base import ParsedDocument
from doc_intel.schema import (
    ContractExtraction,
    ExtractionMetadata,
    ExtractionResult,
    FieldValidationError,
    ValidationStatus,
)
from doc_intel.tracing import set_span_attributes, trace_span
from doc_intel.validator import (
    format_validation_feedback,
    normalize_and_validate_extraction,
    quarantine_invalid_fields,
)

# USD per 1M tokens: (input_per_1m, output_per_1m)
MODEL_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
}

SYSTEM_PROMPT = """You are a precise legal contract extraction assistant.
Extract structured contract fields strictly from the provided document text.

Rules:
1. Strict abstention: NEVER guess, infer unstated facts, or fabricate clauses. If a scalar field is not explicitly stated, set value=null and source_quote=null. If a clause is not explicitly present, set present=false, summary=null, and source_quote=null. If parties are not identifiable, set values=[] and source_quote=null.
2. Grounding: Every non-null extraction or present=true clause MUST include a concise verbatim source_quote copied directly from the contract text.
3. Dates: Format agreement_date, effective_date, and expiration_date as YYYY-MM-DD when full day, month, and year are stated. If only a partial date or relative rule (e.g., "three years from the Effective Date") is stated, preserve the exact stated text concisely.
4. Parties: Extract the full legal entity names of the contracting parties (not signatories or witnesses).
5. Clauses:
   - renewal_term: provisions describing automatic renewal, extension, or renewal terms.
   - non_compete: covenants restricting a party from competing in a business or territory.
   - cap_on_liability: provisions placing a monetary cap or ceiling on damages/liability.
   - uncapped_liability: provisions explicitly stating liability is unlimited or carving out exceptions from a liability cap.
"""


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate API cost in USD from model pricing table."""
    for prefix, (in_rate, out_rate) in MODEL_PRICING_USD_PER_1M.items():
        if model == prefix or model.startswith(f"{prefix}-"):
            cost = (input_tokens * in_rate + output_tokens * out_rate) / 1_000_000
            return round(cost, 6)
    return 0.0


def _parse_response_payload(response: Any, filename: str) -> ContractExtraction:
    raw_parsed = getattr(response, "parsed", None)
    if isinstance(raw_parsed, ContractExtraction):
        return raw_parsed
    if isinstance(raw_parsed, dict):
        return ContractExtraction.model_validate(raw_parsed)
    if raw_parsed is None:
        raw_text = getattr(response, "text", None)
        if raw_text:
            return ContractExtraction.model_validate_json(raw_text)
        raise ValueError(
            f"Structured extraction returned no parsed payload for {filename}"
        )
    return ContractExtraction.model_validate(raw_parsed)


def _build_retry_contents(
    base_contents: Any,
    previous_extraction: ContractExtraction | None,
    errors: list[FieldValidationError],
) -> Any:
    feedback = format_validation_feedback(errors)
    prev_json = (
        previous_extraction.model_dump_json(indent=2)
        if previous_extraction is not None
        else "{}"
    )
    retry_instruction = (
        "\n\nYour previous extraction failed validation with the following error(s):\n"
        f"{feedback}\n\n"
        f"Previous JSON:\n{prev_json}\n\n"
        "Return a corrected ContractExtraction JSON that fixes ONLY the listed validation "
        "errors while preserving all valid fields unchanged. If a field has no verifiable "
        "verbatim quote in the document, set it to absent (null / [] / present=false)."
    )
    if isinstance(base_contents, list):
        return [*base_contents, retry_instruction]
    return f"{base_contents}{retry_instruction}"


class ContractExtractor:
    """Extract a validated ContractExtraction from a ParsedDocument via Gemini Structured Outputs."""

    def __init__(
        self,
        model: str = "gemini-2.5-flash",
        max_chars: int = 200_000,
        client: Any | None = None,
        max_retries: int = 1,
        verify_quote_grounding: bool = True,
    ) -> None:
        self.model = model
        self.max_chars = max_chars
        self._client = client
        self.max_retries = max(0, max_retries)
        self.verify_quote_grounding = verify_quote_grounding

    def _get_client(self) -> Any:
        if self._client is None:
            api_key = os.getenv("GEMINI_API_KEY")
            self._client = genai.Client(api_key=api_key) if api_key else genai.Client()
        return self._client

    def extract(self, document: ParsedDocument) -> ExtractionResult:
        """Run structured extraction with semantic validation, bounded retry, and quarantine."""
        truncated = False
        if document.pdf_path and not document.markdown:
            pdf_bytes = Path(document.pdf_path).read_bytes()
            base_contents: Any = [
                types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf"),
                (
                    f"Filename: {document.filename}\n\n"
                    "Extract the structured contract fields directly from the attached PDF document."
                ),
            ]
        else:
            text = document.markdown
            if len(text) > self.max_chars:
                text = text[: self.max_chars]
                truncated = True
            base_contents = (
                f"Filename: {document.filename}\n\n"
                f"Contract Text (Markdown):\n{text}"
            )

        source_text = document.markdown if document.markdown else None
        client = self._get_client()

        total_elapsed = 0.0
        total_input_tokens = 0
        total_output_tokens = 0
        last_extraction: ContractExtraction | None = None
        last_errors: list[FieldValidationError] = []

        final_extraction: ContractExtraction | None = None
        final_errors: list[FieldValidationError] = []
        validation_status: ValidationStatus = "valid"
        attempts_used = 1

        max_attempts = self.max_retries + 1
        for attempt in range(1, max_attempts + 1):
            attempt_contents = (
                base_contents
                if attempt == 1
                else _build_retry_contents(base_contents, last_extraction, last_errors)
            )

            parsed: ContractExtraction | None = None
            with trace_span(
                "extract",
                kind="LLM",
                attributes={
                    "llm.model_name": self.model,
                    "extract.attempt": attempt,
                    "doc.filename": document.filename,
                    "doc.parser": document.parser_name,
                },
            ) as span:
                start = time.perf_counter()
                response = client.models.generate_content(
                    model=self.model,
                    contents=attempt_contents,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        temperature=0.0,
                        response_mime_type="application/json",
                        response_json_schema=ContractExtraction.model_json_schema(),
                    ),
                )
                attempt_elapsed = round(time.perf_counter() - start, 3)
                total_elapsed = round(total_elapsed + attempt_elapsed, 3)

                usage = getattr(response, "usage_metadata", None)
                in_tok = int(getattr(usage, "prompt_token_count", 0) or 0) if usage else 0
                out_tok = int(getattr(usage, "candidates_token_count", 0) or 0) if usage else 0
                total_input_tokens += in_tok
                total_output_tokens += out_tok

                set_span_attributes(
                    span,
                    {
                        "llm.token_count.prompt": in_tok,
                        "llm.token_count.completion": out_tok,
                        "llm.cost_usd": estimate_cost_usd(self.model, in_tok, out_tok),
                        "extract.latency_s": attempt_elapsed,
                    },
                )

                try:
                    parsed = _parse_response_payload(response, document.filename)
                    set_span_attributes(span, {"output.value": parsed.model_dump_json()})
                except (ValueError, ValidationError) as exc:
                    if attempt >= max_attempts:
                        raise
                    last_errors = [
                        FieldValidationError(
                            field="__root__",
                            rule="schema_parse_error",
                            message=str(exc),
                        )
                    ]
                    continue

            with trace_span(
                "validate",
                kind="GUARDRAIL",
                attributes={
                    "extract.attempt": attempt,
                    "doc.filename": document.filename,
                },
            ) as vspan:
                normalized, errors = normalize_and_validate_extraction(
                    parsed,
                    source_text=source_text,
                    verify_quote_grounding=self.verify_quote_grounding,
                )
                set_span_attributes(
                    vspan,
                    {
                        "validation.passed": len(errors) == 0,
                        "validation.error_count": len(errors),
                        "validation.errors": [e.model_dump() for e in errors]
                        if errors
                        else None,
                    },
                )

            if not errors:
                final_extraction = normalized
                final_errors = []
                validation_status = "valid"
                attempts_used = attempt
                break

            if attempt >= max_attempts:
                final_extraction, final_errors = quarantine_invalid_fields(normalized, errors)
                validation_status = "partial"
                attempts_used = attempt
                break

            last_extraction = normalized
            last_errors = errors

        if final_extraction is None:  # pragma: no cover - defensive fallback
            raise ValueError(f"Extraction failed for {document.filename}")

        metadata = ExtractionMetadata(
            filename=document.filename,
            parser=document.parser_name,
            model=self.model,
            page_count=document.page_count,
            parse_time_s=document.parse_time_s,
            extract_time_s=total_elapsed,
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
            estimated_cost_usd=estimate_cost_usd(
                self.model, total_input_tokens, total_output_tokens
            ),
            truncated=truncated,
            extracted_at=datetime.now(timezone.utc).isoformat(),
            attempts=attempts_used,
        )
        return ExtractionResult(
            metadata=metadata,
            extraction=final_extraction,
            validation_status=validation_status,
            validation_errors=final_errors,
        )
