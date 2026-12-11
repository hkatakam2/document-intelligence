"""Tests for CUAD parsing, bucket classification, and ground-truth normalization."""

from __future__ import annotations

from doc_intel.dataset import (
    build_column_lookup,
    classify_pdf_bucket,
    extract_ground_truth_record,
    parse_cuad_list,
)


def test_parse_cuad_list_variants() -> None:
    assert parse_cuad_list(None) == []
    assert parse_cuad_list("") == []
    assert parse_cuad_list("[]") == []
    assert parse_cuad_list("['']") == []
    assert parse_cuad_list("['Delaware']") == ["Delaware"]
    assert parse_cuad_list("['Acme Corp.', 'Beta Inc.']") == ["Acme Corp.", "Beta Inc."]
    assert parse_cuad_list("Plain fallback text") == ["Plain fallback text"]


def test_classify_pdf_bucket() -> None:
    assert classify_pdf_bucket(page_count=12, chars_per_page=45.0) == "scanned_or_messy"
    assert classify_pdf_bucket(page_count=4, chars_per_page=1500.0) == "short_digital"
    assert classify_pdf_bucket(page_count=8, chars_per_page=200.0) == "short_digital"
    assert classify_pdf_bucket(page_count=15, chars_per_page=2100.0) == "medium_digital"
    assert classify_pdf_bucket(page_count=32, chars_per_page=2500.0) == "long_digital"


def test_extract_ground_truth_record_case_insensitive_columns() -> None:
    headers = [
        "Filename",
        "Agreement Date",
        "Agreement Date-Answer",
        "Effective Date",
        "Effective Date-Answer",
        "Expiration Date",
        "Expiration Date-Answer",
        "Parties",
        "Parties-Answer",
        "Governing Law",
        "Governing Law-Answer",
        "Renewal Term",
        "Renewal Term-Answer",
        "Non-Compete",
        "Non-Compete-Answer",
        "Cap On Liability",
        "Cap On Liability-Answer",
        "Uncapped Liability",
        "Uncapped Liability-Answer",
    ]
    row = {
        "Filename": "sample.pdf",
        "Agreement Date": "['January 1, 2020']",
        "Agreement Date-Answer": "2020-01-01",
        "Effective Date": "[]",
        "Effective Date-Answer": "",
        "Expiration Date": "[]",
        "Expiration Date-Answer": "",
        "Parties": "['Alpha Inc.', 'Beta LLC']",
        "Parties-Answer": "",
        "Governing Law": "['New York']",
        "Governing Law-Answer": "New York",
        "Renewal Term": "[]",
        "Renewal Term-Answer": "No",
        "Non-Compete": "['Vendor shall not compete for 2 years.']",
        "Non-Compete-Answer": "Yes",
        "Cap On Liability": "['Liability capped at $100,000.']",
        "Cap On Liability-Answer": "Yes",
        "Uncapped Liability": "[]",
        "Uncapped Liability-Answer": "No",
    }

    col_lookup = build_column_lookup(headers)
    fields, positive_count = extract_ground_truth_record(row, col_lookup)

    assert positive_count == 5
    assert fields["agreement_date"]["present"] is True
    assert fields["agreement_date"]["answer_label"] == "2020-01-01"
    assert fields["effective_date"]["present"] is False
    assert fields["parties"]["values"] == ["Alpha Inc.", "Beta LLC"]
    assert fields["cap_on_liability"]["present"] is True
    assert fields["cap_on_liability"]["spans"] == ["Liability capped at $100,000."]
    assert fields["renewal_term"]["present"] is False
