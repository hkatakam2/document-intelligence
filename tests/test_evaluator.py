"""Tests for evaluation normalization and per-field scoring."""

from __future__ import annotations

import pytest

from doc_intel.evaluator import (
    evaluate_document,
    normalize_date,
    normalize_entity,
    normalize_jurisdiction,
    token_f1,
)
from doc_intel.schema import ClauseField, ContractExtraction, PartiesField, ScalarField


def test_normalize_date_formats() -> None:
    assert normalize_date("2009-04-15") == "2009-04-15"
    assert normalize_date("4/15/09") == "2009-04-15"
    assert normalize_date("2/17/99") == "1999-02-17"
    assert normalize_date("15 April, 2009") == "2009-04-15"
    assert normalize_date("1s t day of October 2008") == "2008-10-01"
    assert normalize_date("perpetual") is None
    assert normalize_date("07/[]/2013") is None


def test_normalize_jurisdiction_and_entity() -> None:
    assert normalize_jurisdiction("the laws of the State of Florida, USA") == "florida usa"
    assert normalize_jurisdiction("Ontario, Canada") == "ontario canada"
    assert normalize_entity("Tickets.com, Inc.") == "tickets com"
    assert normalize_entity("Rubicon Software Group plc") == "rubicon software group"


def test_token_f1() -> None:
    assert token_f1("the quick brown fox", "quick brown fox") == pytest.approx(0.8571, abs=1e-4)
    assert token_f1(None, "quick fox") is None
    assert token_f1("alpha beta", "gamma delta") == 0.0


def _base_extraction() -> ContractExtraction:
    return ContractExtraction(
        agreement_date=ScalarField(value="2008-10-01", source_quote="1st day of October 2008"),
        effective_date=ScalarField(value="2008-10-01", source_quote="October 1, 2008"),
        expiration_date=ScalarField(value="perpetual", source_quote="perpetual term"),
        parties=PartiesField(
            values=["System Associates, Inc.", "Rubicon Software Group plc"],
            source_quote="System Associates, Inc. and Rubicon Software Group plc",
        ),
        governing_law=ScalarField(value="Ontario", source_quote="laws of Ontario"),
        renewal_term=ClauseField(
            present=True,
            summary="Renews annually",
            source_quote="automatically renew for additional one year terms",
        ),
        non_compete=ClauseField(present=True, summary="Restricted", source_quote="shall not compete"),
        cap_on_liability=ClauseField(present=False, summary=None, source_quote=None),
        uncapped_liability=ClauseField(present=False, summary=None, source_quote=None),
    )


def test_evaluate_document_confusion_cases() -> None:
    gt_fields = {
        "agreement_date": {"present": True, "values": ["1s t day of October 2008"], "answer_label": "10/1/08"},
        "effective_date": {"present": True, "values": ["November 1, 2008"], "answer_label": "11/1/08"},
        "expiration_date": {"present": True, "values": ["perpetual"], "answer_label": "perpetual"},
        "parties": {"present": True, "values": ["System Associates, Inc.", "Rubicon", "ISA"]},
        "governing_law": {"present": True, "values": ["Ontario, Canada"], "answer_label": "Ontario, Canada"},
        "renewal_term": {"present": True, "spans": ["shall automatically renew for additional one (1) year terms"]},
        "non_compete": {"present": False, "spans": []},
        "cap_on_liability": {"present": True, "spans": ["liability shall not exceed $100,000"]},
        "uncapped_liability": {"present": False, "spans": []},
    }

    scores = {
        s.field_name: s
        for s in evaluate_document(
            run_id="r1",
            filename="contract.pdf",
            bucket="short_digital",
            extraction=_base_extraction(),
            gt_fields=gt_fields,
        )
    }

    # TP via date normalization ("10/1/08" == "2008-10-01")
    assert scores["agreement_date"].error_type == "tp"
    assert scores["agreement_date"].tp == 1

    # Value mismatch ("2008-10-01" != "11/1/08")
    assert scores["effective_date"].error_type == "value_mismatch"
    assert scores["effective_date"].fp == 1
    assert scores["effective_date"].fn == 1

    # TP via non-date string fallback ("perpetual")
    assert scores["expiration_date"].error_type == "tp"

    # TP for parties with CUAD alias/shorthand matching
    assert scores["parties"].error_type == "tp"
    assert scores["parties"].span_overlap_f1 == pytest.approx(1.0)

    # TP for governing_law subset match ("Ontario" <= "Ontario, Canada")
    assert scores["governing_law"].error_type == "tp"

    # Clause TP with span overlap F1
    assert scores["renewal_term"].error_type == "tp"
    assert scores["renewal_term"].span_overlap_f1 is not None
    assert scores["renewal_term"].span_overlap_f1 > 0.5

    # Clause FP / FN / TN
    assert scores["non_compete"].error_type == "false_positive"
    assert scores["non_compete"].fp == 1
    assert scores["cap_on_liability"].error_type == "false_negative"
    assert scores["cap_on_liability"].fn == 1
    assert scores["uncapped_liability"].error_type == "tn"
    assert scores["uncapped_liability"].tn == 1


def test_evaluate_document_when_extraction_failed() -> None:
    gt_fields = {
        "agreement_date": {"present": True, "values": ["1/1/20"], "answer_label": "1/1/20"},
        "effective_date": {"present": False, "values": [], "answer_label": None},
        "expiration_date": {"present": False, "values": [], "answer_label": None},
        "parties": {"present": False, "values": []},
        "governing_law": {"present": False, "values": [], "answer_label": None},
        "renewal_term": {"present": False, "spans": []},
        "non_compete": {"present": False, "spans": []},
        "cap_on_liability": {"present": False, "spans": []},
        "uncapped_liability": {"present": False, "spans": []},
    }
    scores = {
        s.field_name: s
        for s in evaluate_document(
            run_id="r1",
            filename="bad.pdf",
            bucket="scanned_or_messy",
            extraction=None,
            gt_fields=gt_fields,
        )
    }
    assert scores["agreement_date"].error_type == "extraction_failed"
    assert scores["agreement_date"].fn == 1
    assert scores["non_compete"].error_type == "extraction_failed"
    assert scores["non_compete"].tn == 1
