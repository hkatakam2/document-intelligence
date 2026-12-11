"""Tests for the contract extraction Pydantic schema."""

from __future__ import annotations

import pytest
from google.genai import types
from pydantic import ValidationError

from doc_intel.schema import (
    CUAD_FIELD_MAP,
    ClauseField,
    ContractExtraction,
    PartiesField,
    ScalarField,
)


def _sample_extraction() -> ContractExtraction:
    return ContractExtraction(
        agreement_date=ScalarField(
            value="2020-01-15",
            source_quote="This Agreement is dated as of January 15, 2020.",
        ),
        effective_date=ScalarField(value="2020-02-01", source_quote="Effective February 1, 2020."),
        expiration_date=ScalarField(value=None, source_quote=None),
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
            summary="Automatically renews for successive 1-year periods.",
            source_quote="shall automatically renew for successive one-year terms",
        ),
        non_compete=ClauseField(present=False, summary=None, source_quote=None),
        cap_on_liability=ClauseField(
            present=True,
            summary="Capped at fees paid in the prior 12 months.",
            source_quote="aggregate liability shall not exceed fees paid in the preceding 12 months",
        ),
        uncapped_liability=ClauseField(present=False, summary=None, source_quote=None),
    )


def test_contract_extraction_round_trip() -> None:
    model = _sample_extraction()
    payload = model.model_dump_json()
    restored = ContractExtraction.model_validate_json(payload)
    assert restored == model
    assert restored.expiration_date.value is None
    assert restored.non_compete.present is False


def test_gemini_structured_output_schema_compatible() -> None:
    json_schema = ContractExtraction.model_json_schema()
    assert json_schema["type"] == "object"
    assert json_schema["additionalProperties"] is False
    assert set(json_schema["properties"].keys()) == set(CUAD_FIELD_MAP.keys())

    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_json_schema=json_schema,
    )
    assert config.response_mime_type == "application/json"
    assert config.response_json_schema == json_schema


def test_extra_forbid_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        ScalarField(value="2020-01-01", source_quote="quote", unexpected="nope")  # type: ignore[call-arg]

    data = _sample_extraction().model_dump()
    data["extra_clause"] = {"present": True}
    with pytest.raises(ValidationError):
        ContractExtraction.model_validate(data)
