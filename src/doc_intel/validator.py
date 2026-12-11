"""Semantic, cross-field, and grounding validators with field quarantine."""

from __future__ import annotations

import re
from collections import Counter
from datetime import datetime

from doc_intel.evaluator import normalize_date, tokenize
from doc_intel.schema import (
    CUAD_FIELD_MAP,
    ClauseField,
    ContractExtraction,
    FieldValidationError,
    PartiesField,
    ScalarField,
)

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_NUMERIC_DATE_RE = re.compile(r"^\d{1,4}[-/]\d{1,2}[-/]\d{1,4}$")
_DATE_FIELDS = ("agreement_date", "effective_date", "expiration_date")


def _clean_optional_str(val: str | None) -> str | None:
    if val is None:
        return None
    stripped = val.strip()
    return stripped if stripped else None


def _is_valid_iso_date(val: str | None) -> bool:
    if not val or not _ISO_DATE_RE.fullmatch(val):
        return False
    try:
        datetime.strptime(val, "%Y-%m-%d")
        return True
    except ValueError:
        return False


def is_quote_grounded(
    quote: str,
    source_text: str,
    min_token_overlap: float = 0.7,
) -> bool:
    """Verify via normalized sequence or token containment that a quote appears in source_text."""
    quote_tokens = tokenize(quote)
    if not quote_tokens:
        return False
    doc_tokens = tokenize(source_text)
    if not doc_tokens:
        return False

    if " ".join(quote_tokens) in " ".join(doc_tokens):
        return True

    overlap = sum((Counter(quote_tokens) & Counter(doc_tokens)).values())
    containment = overlap / len(quote_tokens)
    if len(quote_tokens) < 4:
        return containment >= 1.0
    return containment >= min_token_overlap


def normalize_and_validate_extraction(
    extraction: ContractExtraction,
    source_text: str | None = None,
    verify_quote_grounding: bool = True,
) -> tuple[ContractExtraction, list[FieldValidationError]]:
    """Normalize whitespace/dates and run semantic, cross-field, and grounding checks."""
    cleaned = extraction.model_copy(deep=True)
    errors: list[FieldValidationError] = []

    # 1. Clean whitespace on all fields.
    for field_name in ("agreement_date", "effective_date", "expiration_date", "governing_law"):
        sf: ScalarField = getattr(cleaned, field_name)
        sf.value = _clean_optional_str(sf.value)
        sf.source_quote = _clean_optional_str(sf.source_quote)

    cleaned.parties.values = [v.strip() for v in cleaned.parties.values if v and v.strip()]
    cleaned.parties.source_quote = _clean_optional_str(cleaned.parties.source_quote)

    for field_name in ("renewal_term", "non_compete", "cap_on_liability", "uncapped_liability"):
        cf: ClauseField = getattr(cleaned, field_name)
        cf.summary = _clean_optional_str(cf.summary)
        cf.source_quote = _clean_optional_str(cf.source_quote)

    # 2. Validate & normalize date fields.
    for field_name in _DATE_FIELDS:
        sf = getattr(cleaned, field_name)
        if sf.value is None:
            continue
        if _ISO_DATE_RE.fullmatch(sf.value):
            if not _is_valid_iso_date(sf.value):
                errors.append(
                    FieldValidationError(
                        field=field_name,
                        rule="date_format_invalid",
                        message=f"'{sf.value}' is not a valid calendar ISO date (YYYY-MM-DD).",
                    )
                )
        elif _NUMERIC_DATE_RE.fullmatch(sf.value):
            iso = normalize_date(sf.value)
            if iso is None:
                errors.append(
                    FieldValidationError(
                        field=field_name,
                        rule="date_format_invalid",
                        message=f"'{sf.value}' is not a valid calendar date.",
                    )
                )
            else:
                sf.value = iso
        else:
            iso = normalize_date(sf.value)
            if iso is not None:
                sf.value = iso

    # 3. Cross-field chronological consistency: expiration_date >= effective_date.
    eff_val = cleaned.effective_date.value
    exp_val = cleaned.expiration_date.value
    if _is_valid_iso_date(eff_val) and _is_valid_iso_date(exp_val) and exp_val < eff_val:
        errors.append(
            FieldValidationError(
                field="expiration_date",
                rule="date_order_invalid",
                message=(
                    f"expiration_date ({exp_val}) cannot be earlier than "
                    f"effective_date ({eff_val})."
                ),
            )
        )

    # 4. Grounding consistency + absent-field contradiction + quote-in-document checks.
    check_grounding = bool(verify_quote_grounding and source_text and source_text.strip())

    for field_name in ("agreement_date", "effective_date", "expiration_date", "governing_law"):
        sf = getattr(cleaned, field_name)
        if sf.value is not None:
            if sf.source_quote is None:
                errors.append(
                    FieldValidationError(
                        field=field_name,
                        rule="missing_source_quote",
                        message=f"{field_name} has value '{sf.value}' but source_quote is null.",
                    )
                )
            elif check_grounding and not is_quote_grounded(sf.source_quote, source_text or ""):
                errors.append(
                    FieldValidationError(
                        field=field_name,
                        rule="ungrounded_source_quote",
                        message=f"source_quote for {field_name} could not be found in the parsed document.",
                    )
                )
        elif sf.source_quote is not None:
            errors.append(
                FieldValidationError(
                    field=field_name,
                    rule="contradictory_absent_field",
                    message=f"{field_name} has value=null but source_quote is non-null.",
                )
            )

    if cleaned.parties.values:
        if cleaned.parties.source_quote is None:
            errors.append(
                FieldValidationError(
                    field="parties",
                    rule="missing_source_quote",
                    message="parties has extracted values but source_quote is null.",
                )
            )
        elif check_grounding and not is_quote_grounded(
            cleaned.parties.source_quote, source_text or ""
        ):
            errors.append(
                FieldValidationError(
                    field="parties",
                    rule="ungrounded_source_quote",
                    message="source_quote for parties could not be found in the parsed document.",
                )
            )
    elif cleaned.parties.source_quote is not None:
        errors.append(
            FieldValidationError(
                field="parties",
                rule="contradictory_absent_field",
                message="parties is empty but source_quote is non-null.",
            )
        )

    for field_name in ("renewal_term", "non_compete", "cap_on_liability", "uncapped_liability"):
        cf = getattr(cleaned, field_name)
        if cf.present:
            if cf.source_quote is None:
                errors.append(
                    FieldValidationError(
                        field=field_name,
                        rule="missing_source_quote",
                        message=f"{field_name} has present=true but source_quote is null.",
                    )
                )
            elif check_grounding and not is_quote_grounded(cf.source_quote, source_text or ""):
                errors.append(
                    FieldValidationError(
                        field=field_name,
                        rule="ungrounded_source_quote",
                        message=f"source_quote for {field_name} could not be found in the parsed document.",
                    )
                )
        elif cf.summary is not None or cf.source_quote is not None:
            errors.append(
                FieldValidationError(
                    field=field_name,
                    rule="contradictory_absent_field",
                    message=f"{field_name} has present=false but summary or source_quote is non-null.",
                )
            )

    return cleaned, errors


def quarantine_invalid_fields(
    extraction: ContractExtraction,
    errors: list[FieldValidationError],
) -> tuple[ContractExtraction, list[FieldValidationError]]:
    """Reset failing fields to safe absent defaults while preserving raw quarantined values."""
    sanitized = extraction.model_copy(deep=True)
    enriched: list[FieldValidationError] = []
    failing_fields: set[str] = set()

    for err in errors:
        raw_val = (
            getattr(extraction, err.field).model_dump()
            if err.field in CUAD_FIELD_MAP and hasattr(extraction, err.field)
            else None
        )
        enriched.append(
            err.model_copy(update={"quarantined_value": raw_val})
        )
        if err.field in CUAD_FIELD_MAP:
            failing_fields.add(err.field)

    for field_name in failing_fields:
        _, field_type = CUAD_FIELD_MAP[field_name]
        if field_name == "parties":
            setattr(sanitized, field_name, PartiesField(values=[], source_quote=None))
        elif field_type == "clause":
            setattr(
                sanitized,
                field_name,
                ClauseField(present=False, summary=None, source_quote=None),
            )
        else:
            setattr(sanitized, field_name, ScalarField(value=None, source_quote=None))

    return sanitized, enriched


def format_validation_feedback(errors: list[FieldValidationError]) -> str:
    """Format validation errors as concise bullet points for LLM retry feedback."""
    return "\n".join(f"- {err.field} [{err.rule}]: {err.message}" for err in errors)
