"""Pydantic models: the public API contract and the LLM's structured decision."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

from .config import BOOK_PAGE_COUNT

SourceType = Literal["text", "table", "figure", "formula"]


# --------------------------------------------------------------------------- API


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000, description="Question about the book")

    @field_validator("question")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must not be empty or whitespace only")
        return value


class Source(BaseModel):
    section: str = Field(..., min_length=1)
    page: int = Field(..., ge=1, le=BOOK_PAGE_COUNT, description="PDF page number (1-48)")
    type: SourceType
    label: str = ""


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]


# ------------------------------------------------------------------ LLM decision
# No default values here on purpose: the Gemini structured-output schema does
# not accept defaults, so every field is required (nullable where optional).


class InputValue(BaseModel):
    name: str = Field(description="Input name exactly as listed by the calculator/evaluator")
    number: Optional[float] = Field(description="Numeric value, or null")
    flag: Optional[bool] = Field(description="Boolean value for yes/no conditions, or null")


class SupportQuote(BaseModel):
    evidence_id: str = Field(description="ID of the evidence block the quote is copied from")
    quote: str = Field(description="Short exact phrase copied from that evidence block")


class ToolRequest(BaseModel):
    target_id: str = Field(description="Calculator formula ID or figure ID from the provided lists")
    inputs: list[InputValue]


class LLMDecision(BaseModel):
    status: Literal["answer", "abstain", "calculate", "evaluate_figure"]
    premise_ok: bool = Field(description="False if the question assumes something the evidence contradicts")
    answer: str
    evidence_ids: list[str]
    support: list[SupportQuote]
    calculation: Optional[ToolRequest]
    figure_evaluation: Optional[ToolRequest]


_DECISION_DEFAULTS = {
    "premise_ok": True,
    "answer": "",
    "evidence_ids": [],
    "support": [],
    "calculation": None,
    "figure_evaluation": None,
}


def decision_from_dict(data: dict) -> LLMDecision:
    """Validate a raw JSON object from the LLM, tolerating omitted optional keys."""
    if not isinstance(data, dict):
        raise ValueError("LLM output is not a JSON object")
    merged = {**_DECISION_DEFAULTS, **data}
    for key in ("calculation", "figure_evaluation"):
        req = merged.get(key)
        if isinstance(req, dict):
            req.setdefault("inputs", [])
            for item in req["inputs"] or []:
                if isinstance(item, dict):
                    item.setdefault("number", None)
                    item.setdefault("flag", None)
    return LLMDecision.model_validate(merged)
