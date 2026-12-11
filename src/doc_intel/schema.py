"""Pydantic v2 contract extraction schema and CUAD field mapping."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ScalarField(BaseModel):
    """A single extracted scalar value (e.g., date or jurisdiction) with grounding quote."""

    model_config = ConfigDict(extra="forbid")

    value: str | None = Field(
        default=None,
        description=(
            "Extracted normalized value (YYYY-MM-DD for dates when full date is stated, "
            "or jurisdiction name for governing law). Null if not explicitly stated."
        ),
    )
    source_quote: str | None = Field(
        default=None,
        description="Verbatim quote from the document supporting the value, or null if absent.",
    )


class PartiesField(BaseModel):
    """Contracting parties extracted from the agreement."""

    model_config = ConfigDict(extra="forbid")

    values: list[str] = Field(
        default_factory=list,
        description="List of legal names of the contracting parties. Empty list if not found.",
    )
    source_quote: str | None = Field(
        default=None,
        description="Verbatim quote from the document naming the parties, or null if absent.",
    )


class ClauseField(BaseModel):
    """Presence, concise summary, and verbatim evidence for a legal clause."""

    model_config = ConfigDict(extra="forbid")

    present: bool = Field(
        description="True only if the clause is explicitly present in the contract."
    )
    summary: str | None = Field(
        default=None,
        description="Concise summary of the clause terms if present, else null.",
    )
    source_quote: str | None = Field(
        default=None,
        description="Verbatim excerpt from the contract supporting the clause if present, else null.",
    )


class ContractExtraction(BaseModel):
    """Structured extraction across 9 core CUAD contract fields."""

    model_config = ConfigDict(extra="forbid")

    # Dates / Scalars
    agreement_date: ScalarField = Field(
        description="The date the contract was signed or entered into ('Agreement Date')."
    )
    effective_date: ScalarField = Field(
        description="The date the contract takes effect ('Effective Date')."
    )
    expiration_date: ScalarField = Field(
        description="The date the contract expires or terminates ('Expiration Date')."
    )

    # Entities
    parties: PartiesField = Field(
        description="The contracting parties bound by the agreement ('Parties')."
    )
    governing_law: ScalarField = Field(
        description="State, country, or jurisdiction governing the contract ('Governing Law')."
    )

    # Clauses
    renewal_term: ClauseField = Field(
        description="Terms governing renewal or automatic extension of the contract ('Renewal Term')."
    )
    non_compete: ClauseField = Field(
        description="Restrictions on competing with a counterparty ('Non-Compete')."
    )
    cap_on_liability: ClauseField = Field(
        description="Provisions capping or limiting monetary liability ('Cap on Liability')."
    )
    uncapped_liability: ClauseField = Field(
        description="Provisions carving out or specifying uncapped liability ('Uncapped Liability')."
    )


ValidationStatus = Literal["valid", "partial", "failed"]


class FieldValidationError(BaseModel):
    """Structured semantic, cross-field, or grounding validation error for one field."""

    model_config = ConfigDict(extra="forbid")

    field: str
    rule: str
    message: str
    quarantined_value: Any | None = None


class ExtractionMetadata(BaseModel):
    """Operational metadata and cost telemetry for one extraction run."""

    model_config = ConfigDict(extra="forbid")

    filename: str
    parser: str
    model: str
    page_count: int
    parse_time_s: float
    extract_time_s: float
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    truncated: bool
    extracted_at: str
    attempts: int = 1


class ExtractionResult(BaseModel):
    """Combined extraction payload, validation envelope, and run metadata."""

    model_config = ConfigDict(extra="forbid")

    metadata: ExtractionMetadata
    extraction: ContractExtraction
    validation_status: ValidationStatus = "valid"
    validation_errors: list[FieldValidationError] = Field(default_factory=list)


FieldType = Literal["date", "entity", "clause"]

CUAD_FIELD_MAP: dict[str, tuple[str, FieldType]] = {
    "agreement_date": ("Agreement Date", "date"),
    "effective_date": ("Effective Date", "date"),
    "expiration_date": ("Expiration Date", "date"),
    "parties": ("Parties", "entity"),
    "governing_law": ("Governing Law", "entity"),
    "renewal_term": ("Renewal Term", "clause"),
    "non_compete": ("Non-Compete", "clause"),
    "cap_on_liability": ("Cap on Liability", "clause"),
    "uncapped_liability": ("Uncapped Liability", "clause"),
}
