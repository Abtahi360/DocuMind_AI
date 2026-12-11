import pytest
from pydantic import ValidationError

from app.citation_validator import build_sources, check_support, filter_evidence_ids, quote_supported
from app.schemas import AskRequest, Source, SupportQuote, decision_from_dict


def test_filter_evidence_ids_rejects_invented_ids():
    valid, invalid = filter_evidence_ids(["a", "zzz", "a", "b"], ["a", "b", "c"])
    assert valid == ["a", "b"] and invalid == ["zzz"]


def test_quote_support_is_punctuation_insensitive_but_exact():
    text = "Ridge regression adds a penalty — it rarely sets any weight exactly to zero."
    assert quote_supported("rarely sets any weight exactly to zero", text)
    assert quote_supported("Rarely sets any weight, exactly to zero!", text)
    assert not quote_supported("always sets weights exactly to zero", text)
    assert not quote_supported("to zero", text)  # too short to count as support


def test_check_support_drops_unverified_ids():
    evidence = {"x": {"text": "Lasso tends to drive many weights to exactly zero."}, "y": {"text": "Unrelated text."}}
    report = check_support(
        ["x", "y"],
        [SupportQuote(evidence_id="x", quote="drive many weights to exactly zero"), SupportQuote(evidence_id="y", quote="lasso drives weights to zero")],
        evidence,
    )
    assert report.verified_ids == ["x"] and report.unverified_ids == ["y"]


def test_build_sources_uses_manifest_and_dedupes(fake_kb):
    sources = build_sources(["table:3.5.1", "table:3.5.1", "unknown", "text:0001"], fake_kb.by_id)
    assert [s.model_dump() for s in sources] == [
        {"section": "3.5 Regularisation", "page": 18, "type": "table", "label": "Table 3.5.1"},
        {"section": "3.5 Regularisation", "page": 17, "type": "text", "label": ""},
    ]


def test_source_schema_validation():
    with pytest.raises(ValidationError):
        Source(section="x", page=49, type="text")
    with pytest.raises(ValidationError):
        Source(section="x", page=3, type="image")


def test_question_validation():
    for bad in ["", "   ", "\n\t"]:
        with pytest.raises(ValidationError):
            AskRequest(question=bad)
    with pytest.raises(ValidationError):
        AskRequest(question="x" * 2001)
    assert AskRequest(question="  hi ").question == "hi"


def test_decision_defaults_and_validation():
    decision = decision_from_dict({"status": "abstain"})
    assert decision.evidence_ids == [] and decision.calculation is None
    with pytest.raises(ValidationError):
        decision_from_dict({"status": "guess"})
