"""Tests for semantic, cross-field, and quote-grounding validators."""

from __future__ import annotations

from doc_intel.schema import ClauseField, ContractExtraction, PartiesField, ScalarField
from doc_intel.validator import (
    normalize_and_validate_extraction,
    quarantine_invalid_fields,
)


def _valid_extraction() -> ContractExtraction:
    return ContractExtraction(
        agreement_date=ScalarField(
            value="January 15, 2020",
            source_quote="This Agreement is dated as of January 15, 2020.",
        ),
        effective_date=ScalarField(
            value="2020-02-01",
            source_quote="Effective February 1, 2020.",
        ),
        expiration_date=ScalarField(
            value="2022-02-01",
            source_quote="shall expire on February 1, 2022",
        ),
        parties=PartiesField(
            values=["Acme Corp.", "Beta LLC"],
            source_quote="between Acme Corp. and Beta LLC",
        ),
        governing_law=ScalarField(
            value="Delaware",
            source_quote="governed by the laws of the State of Delaware",
        ),
        renewal_term=ClauseField(
            present=True,
            summary="Renews for 1-year terms.",
            source_quote="shall automatically renew for one-year terms",
        ),
        non_compete=ClauseField(present=False, summary=None, source_quote=None),
        cap_on_liability=ClauseField(present=False, summary=None, source_quote=None),
        uncapped_liability=ClauseField(present=False, summary=None, source_quote=None),
    )


_SOURCE_DOC = (
    "This Agreement is dated as of January 15, 2020. Effective February 1, 2020, "
    "between Acme Corp. and Beta LLC. It shall expire on February 1, 2022, and "
    "shall automatically renew for one-year terms. Governed by the laws of the "
    "State of Delaware."
)


def test_valid_extraction_normalizes_full_date_and_passes() -> None:
    cleaned, errors = normalize_and_validate_extraction(
        _valid_extraction(),
        source_text=_SOURCE_DOC,
        verify_quote_grounding=True,
    )
    assert errors == []
    assert cleaned.agreement_date.value == "2020-01-15"


def test_relative_date_strings_are_preserved() -> None:
    ext = _valid_extraction()
    ext.expiration_date = ScalarField(
        value="three years from the Effective Date",
        source_quote="shall expire on February 1, 2022",
    )
    cleaned, errors = normalize_and_validate_extraction(ext, source_text=_SOURCE_DOC)
    assert errors == []
    assert cleaned.expiration_date.value == "three years from the Effective Date"


def test_invalid_calendar_date_flagged() -> None:
    ext = _valid_extraction()
    ext.agreement_date = ScalarField(
        value="2021-02-30",
        source_quote="This Agreement is dated as of January 15, 2020.",
    )
    _, errors = normalize_and_validate_extraction(ext, source_text=_SOURCE_DOC)
    assert any(e.field == "agreement_date" and e.rule == "date_format_invalid" for e in errors)


def test_expiration_before_effective_date_flagged() -> None:
    ext = _valid_extraction()
    ext.expiration_date = ScalarField(
        value="2019-12-31",
        source_quote="shall expire on February 1, 2022",
    )
    _, errors = normalize_and_validate_extraction(ext, source_text=_SOURCE_DOC)
    assert any(e.field == "expiration_date" and e.rule == "date_order_invalid" for e in errors)


def test_missing_source_quote_and_contradictory_absent_fields_flagged() -> None:
    ext = _valid_extraction()
    ext.non_compete = ClauseField(present=True, summary="No competing.", source_quote=None)
    ext.governing_law = ScalarField(value=None, source_quote="State of Delaware")
    ext.cap_on_liability = ClauseField(present=False, summary="Should not exist", source_quote=None)

    _, errors = normalize_and_validate_extraction(ext, source_text=_SOURCE_DOC)
    rules = {(e.field, e.rule) for e in errors}
    assert ("non_compete", "missing_source_quote") in rules
    assert ("governing_law", "contradictory_absent_field") in rules
    assert ("cap_on_liability", "contradictory_absent_field") in rules


def test_ungrounded_quote_checked_only_when_source_text_present() -> None:
    ext = _valid_extraction()
    ext.renewal_term = ClauseField(
        present=True,
        summary="Fake renewal.",
        source_quote="This completely fabricated clause does not appear anywhere in the contract.",
    )

    _, errors_with_text = normalize_and_validate_extraction(
        ext, source_text=_SOURCE_DOC, verify_quote_grounding=True
    )
    assert any(
        e.field == "renewal_term" and e.rule == "ungrounded_source_quote"
        for e in errors_with_text
    )

    # Multimodal gemini-pdf mode has empty source_text, so text-substring check is skipped.
    _, errors_no_text = normalize_and_validate_extraction(
        ext, source_text=None, verify_quote_grounding=True
    )
    assert errors_no_text == []


def test_quarantine_resets_only_failing_fields_and_preserves_raw_values() -> None:
    ext = _valid_extraction()
    ext.non_compete = ClauseField(present=True, summary="Restricted.", source_quote=None)
    ext.expiration_date = ScalarField(
        value="2019-01-01",
        source_quote="shall expire on February 1, 2022",
    )

    cleaned, errors = normalize_and_validate_extraction(ext, source_text=_SOURCE_DOC)
    sanitized, enriched = quarantine_invalid_fields(cleaned, errors)

    assert sanitized.non_compete == ClauseField(present=False, summary=None, source_quote=None)
    assert sanitized.expiration_date == ScalarField(value=None, source_quote=None)
    # Valid fields stay untouched
    assert sanitized.agreement_date.value == "2020-01-15"
    assert sanitized.parties.values == ["Acme Corp.", "Beta LLC"]
    assert sanitized.renewal_term.present is True

    by_field = {e.field: e for e in enriched}
    assert by_field["non_compete"].quarantined_value == {
        "present": True,
        "summary": "Restricted.",
        "source_quote": None,
    }
    assert by_field["expiration_date"].quarantined_value == {
        "value": "2019-01-01",
        "source_quote": "shall expire on February 1, 2022",
    }
