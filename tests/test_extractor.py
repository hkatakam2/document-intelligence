"""Tests for ContractExtractor with a mocked Google Gemini client."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from google.genai import types

from doc_intel.extractor import ContractExtractor
from doc_intel.parsers.base import ParsedDocument
from doc_intel.schema import ClauseField, ContractExtraction, PartiesField, ScalarField


def _mock_extraction() -> ContractExtraction:
    return ContractExtraction(
        agreement_date=ScalarField(value="2021-05-01", source_quote="May 1, 2021"),
        effective_date=ScalarField(value="2021-05-01", source_quote="effective May 1, 2021"),
        expiration_date=ScalarField(value=None, source_quote=None),
        parties=PartiesField(values=["Acme Inc."], source_quote="Acme Inc."),
        governing_law=ScalarField(value="California", source_quote="State of California"),
        renewal_term=ClauseField(present=False, summary=None, source_quote=None),
        non_compete=ClauseField(present=False, summary=None, source_quote=None),
        cap_on_liability=ClauseField(present=False, summary=None, source_quote=None),
        uncapped_liability=ClauseField(present=False, summary=None, source_quote=None),
    )


class _FakeModels:
    def __init__(
        self,
        parsed_obj: ContractExtraction | None,
        text: str | None = None,
    ) -> None:
        self._parsed_obj = parsed_obj
        self._text = text
        self.calls: list[dict] = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        usage_metadata = SimpleNamespace(
            prompt_token_count=1000,
            candidates_token_count=250,
        )
        return SimpleNamespace(
            parsed=self._parsed_obj,
            text=self._text,
            usage_metadata=usage_metadata,
        )


def _make_fake_client(
    parsed_obj: ContractExtraction | None,
    text: str | None = None,
):
    models = _FakeModels(parsed_obj=parsed_obj, text=text)
    client = SimpleNamespace(models=models)
    return client, models


def test_extractor_returns_validated_result_and_telemetry() -> None:
    expected = _mock_extraction()
    fake_client, models = _make_fake_client(expected)
    extractor = ContractExtractor(
        model="gemini-2.5-flash",
        max_chars=50,
        client=fake_client,
        verify_quote_grounding=False,
    )

    doc = ParsedDocument(
        filename="contract.pdf",
        parser_name="docling",
        markdown="X" * 120,
        page_count=3,
        parse_time_s=1.25,
        char_count=120,
    )

    result = extractor.extract(doc)

    assert result.extraction == expected
    assert result.metadata.filename == "contract.pdf"
    assert result.metadata.parser == "docling"
    assert result.metadata.model == "gemini-2.5-flash"
    assert result.metadata.input_tokens == 1000
    assert result.metadata.output_tokens == 250
    assert result.metadata.estimated_cost_usd == pytest.approx(0.0003)
    assert result.metadata.truncated is True
    assert len(models.calls) == 1
    assert (
        models.calls[0]["config"].response_json_schema
        == ContractExtraction.model_json_schema()
    )


class _SequenceModels:
    def __init__(self, responses: list[ContractExtraction]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        idx = min(len(self.calls) - 1, len(self._responses) - 1)
        return SimpleNamespace(
            parsed=self._responses[idx],
            text=None,
            usage_metadata=SimpleNamespace(
                prompt_token_count=400,
                candidates_token_count=100,
            ),
        )


def test_extractor_retries_with_validation_feedback_and_succeeds() -> None:
    bad_first = _mock_extraction()
    bad_first.non_compete = ClauseField(
        present=True,
        summary="No competition allowed.",
        source_quote=None,  # Missing required quote -> triggers retry
    )
    good_second = _mock_extraction()

    models = _SequenceModels([bad_first, good_second])
    fake_client = SimpleNamespace(models=models)
    extractor = ContractExtractor(
        model="gemini-2.5-flash",
        client=fake_client,
        max_retries=1,
        verify_quote_grounding=True,
    )
    doc = ParsedDocument(
        filename="retry.pdf",
        parser_name="docling",
        markdown=(
            "Agreement dated May 1, 2021, effective May 1, 2021, "
            "between Acme Inc. under the laws of the State of California."
        ),
        page_count=1,
        parse_time_s=0.1,
        char_count=110,
    )

    result = extractor.extract(doc)

    assert len(models.calls) == 2
    assert "non_compete" in models.calls[1]["contents"]
    assert "missing_source_quote" in models.calls[1]["contents"]
    assert result.validation_status == "valid"
    assert result.validation_errors == []
    assert result.metadata.attempts == 2
    assert result.metadata.input_tokens == 800
    assert result.metadata.output_tokens == 200
    assert result.metadata.estimated_cost_usd == pytest.approx(0.00024)


def test_extractor_quarantines_failing_field_as_partial_after_retries() -> None:
    bad = _mock_extraction()
    bad.expiration_date = ScalarField(
        value="2020-01-01",  # Earlier than effective_date 2021-05-01
        source_quote="May 1, 2021",
    )

    models = _SequenceModels([bad, bad])
    fake_client = SimpleNamespace(models=models)
    extractor = ContractExtractor(
        model="gemini-2.5-flash",
        client=fake_client,
        max_retries=1,
        verify_quote_grounding=True,
    )
    doc = ParsedDocument(
        filename="partial.pdf",
        parser_name="docling",
        markdown=(
            "Agreement dated May 1, 2021, effective May 1, 2021, "
            "between Acme Inc. under the laws of the State of California."
        ),
        page_count=1,
        parse_time_s=0.1,
        char_count=110,
    )

    result = extractor.extract(doc)

    assert len(models.calls) == 2
    assert result.validation_status == "partial"
    assert result.metadata.attempts == 2
    assert result.extraction.expiration_date.value is None
    assert result.extraction.expiration_date.source_quote is None
    # Valid fields remain intact
    assert result.extraction.agreement_date.value == "2021-05-01"
    assert result.extraction.governing_law.value == "California"
    assert len(result.validation_errors) == 1
    err = result.validation_errors[0]
    assert err.field == "expiration_date"
    assert err.rule == "date_order_invalid"
    assert err.quarantined_value == {"value": "2020-01-01", "source_quote": "May 1, 2021"}
    assert models.calls[0]["config"].response_mime_type == "application/json"


def test_extractor_falls_back_to_response_text_json() -> None:
    expected = _mock_extraction()
    fake_client, _ = _make_fake_client(parsed_obj=None, text=expected.model_dump_json())
    extractor = ContractExtractor(
        model="gemini-4-hydrogen",
        client=fake_client,
        verify_quote_grounding=False,
    )
    doc = ParsedDocument(
        filename="contract.pdf",
        parser_name="docling",
        markdown="Sample text",
        page_count=1,
        parse_time_s=0.1,
        char_count=11,
    )

    result = extractor.extract(doc)
    assert result.extraction == expected
    assert result.metadata.estimated_cost_usd == 0.0


def test_extractor_raises_when_parsed_and_text_empty() -> None:
    fake_client, _ = _make_fake_client(parsed_obj=None, text=None)
    extractor = ContractExtractor(client=fake_client)
    doc = ParsedDocument(
        filename="contract.pdf",
        parser_name="docling",
        markdown="Sample text",
        page_count=1,
        parse_time_s=0.1,
        char_count=11,
    )

    with pytest.raises(ValueError, match="no parsed payload"):
        extractor.extract(doc)


def test_extractor_multimodal_pdf_input(tmp_path: Path) -> None:
    expected = _mock_extraction()
    fake_client, models = _make_fake_client(expected)
    extractor = ContractExtractor(model="gemini-2.5-flash", client=fake_client)

    pdf_bytes = b"%PDF-1.4\n%fake-pdf-payload\n"
    pdf_file = tmp_path / "sample.pdf"
    pdf_file.write_bytes(pdf_bytes)

    doc = ParsedDocument(
        filename="sample.pdf",
        parser_name="gemini-pdf",
        markdown="",
        page_count=2,
        parse_time_s=0.01,
        char_count=0,
        pdf_path=str(pdf_file),
    )

    result = extractor.extract(doc)

    assert result.extraction == expected
    assert result.metadata.parser == "gemini-pdf"
    assert result.metadata.truncated is False
    assert len(models.calls) == 1

    sent_contents = models.calls[0]["contents"]
    assert isinstance(sent_contents, list)
    assert len(sent_contents) == 2
    pdf_part = sent_contents[0]
    assert isinstance(pdf_part, types.Part)
    assert pdf_part.inline_data is not None
    assert pdf_part.inline_data.mime_type == "application/pdf"
    assert pdf_part.inline_data.data == pdf_bytes
    assert (
        models.calls[0]["config"].response_json_schema
        == ContractExtraction.model_json_schema()
    )


class _SequenceModels:
    def __init__(self, responses: list[ContractExtraction]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        idx = min(len(self.calls) - 1, len(self._responses) - 1)
        return SimpleNamespace(
            parsed=self._responses[idx],
            text=None,
            usage_metadata=SimpleNamespace(
                prompt_token_count=400,
                candidates_token_count=100,
            ),
        )


def test_extractor_retries_with_validation_feedback_and_succeeds() -> None:
    bad_first = _mock_extraction()
    bad_first.non_compete = ClauseField(
        present=True,
        summary="No competition allowed.",
        source_quote=None,  # Missing required quote -> triggers retry
    )
    good_second = _mock_extraction()

    models = _SequenceModels([bad_first, good_second])
    fake_client = SimpleNamespace(models=models)
    extractor = ContractExtractor(
        model="gemini-2.5-flash",
        client=fake_client,
        max_retries=1,
        verify_quote_grounding=True,
    )
    doc = ParsedDocument(
        filename="retry.pdf",
        parser_name="docling",
        markdown=(
            "Agreement dated May 1, 2021, effective May 1, 2021, "
            "between Acme Inc. under the laws of the State of California."
        ),
        page_count=1,
        parse_time_s=0.1,
        char_count=110,
    )

    result = extractor.extract(doc)

    assert len(models.calls) == 2
    assert "non_compete" in models.calls[1]["contents"]
    assert "missing_source_quote" in models.calls[1]["contents"]
    assert result.validation_status == "valid"
    assert result.validation_errors == []
    assert result.metadata.attempts == 2
    assert result.metadata.input_tokens == 800
    assert result.metadata.output_tokens == 200
    assert result.metadata.estimated_cost_usd == pytest.approx(0.00024)


def test_extractor_quarantines_failing_field_as_partial_after_retries() -> None:
    bad = _mock_extraction()
    bad.expiration_date = ScalarField(
        value="2020-01-01",  # Earlier than effective_date 2021-05-01
        source_quote="May 1, 2021",
    )

    models = _SequenceModels([bad, bad])
    fake_client = SimpleNamespace(models=models)
    extractor = ContractExtractor(
        model="gemini-2.5-flash",
        client=fake_client,
        max_retries=1,
        verify_quote_grounding=True,
    )
    doc = ParsedDocument(
        filename="partial.pdf",
        parser_name="docling",
        markdown=(
            "Agreement dated May 1, 2021, effective May 1, 2021, "
            "between Acme Inc. under the laws of the State of California."
        ),
        page_count=1,
        parse_time_s=0.1,
        char_count=110,
    )

    result = extractor.extract(doc)

    assert len(models.calls) == 2
    assert result.validation_status == "partial"
    assert result.metadata.attempts == 2
    assert result.extraction.expiration_date.value is None
    assert result.extraction.expiration_date.source_quote is None
    # Valid fields remain intact
    assert result.extraction.agreement_date.value == "2021-05-01"
    assert result.extraction.governing_law.value == "California"
    assert len(result.validation_errors) == 1
    err = result.validation_errors[0]
    assert err.field == "expiration_date"
    assert err.rule == "date_order_invalid"
    assert err.quarantined_value == {"value": "2020-01-01", "source_quote": "May 1, 2021"}
