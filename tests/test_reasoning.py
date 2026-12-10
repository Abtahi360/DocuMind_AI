import pytest

from app.llm import LLMError, StaticProvider
from app.reasoning import ABSTAIN_ANSWER, Answerer
from conftest import FakeRetriever


def make(fake_kb, registry, figures, responses, evidence_ids=None):
    provider = StaticProvider(responses)
    return Answerer(fake_kb, FakeRetriever(fake_kb, evidence_ids), provider, registry, figures), provider


def test_abstain(fake_kb, registry, figures):
    answerer, _ = make(fake_kb, registry, figures, [{"status": "abstain"}])
    response, trace = answerer.answer("What is the default learning rate of Adam?")
    assert response.answer == ABSTAIN_ANSWER and response.sources == []
    assert trace.outcome == "abstain:llm"


def test_answer_with_verified_quote_builds_sources_from_manifest(fake_kb, registry, figures):
    answerer, _ = make(
        fake_kb,
        registry,
        figures,
        [
            {
                "status": "answer",
                "premise_ok": True,
                "answer": "No. Only lasso sets weights exactly to zero; ridge does not.",
                "evidence_ids": ["table:3.5.1", "text:0001", "text:9999"],
                "support": [
                    {"evidence_id": "table:3.5.1", "quote": "Sets weights exactly to zero': Ordinary least squares = no; Ridge = no"},
                    {"evidence_id": "text:0001", "quote": "rarely sets any weight exactly to zero"},
                ],
            }
        ],
    )
    response, trace = answerer.answer("Does ridge regression set weights to exactly zero?")
    assert [s.label for s in response.sources] == ["Table 3.5.1", ""]
    assert response.sources[0].page == 18
    assert trace.dropped_ids == ["text:9999"]


def test_answer_without_supporting_quote_is_rejected(fake_kb, registry, figures):
    answerer, _ = make(
        fake_kb,
        registry,
        figures,
        [{"status": "answer", "answer": "Yes.", "evidence_ids": ["text:0001"], "support": [{"evidence_id": "text:0001", "quote": "ridge always zeroes weights"}]}],
    )
    response, trace = answerer.answer("Does ridge zero weights?")
    assert response.answer == ABSTAIN_ANSWER and response.sources == []
    assert trace.outcome == "abstain:support_check_failed"


def test_calculation_is_done_in_python(fake_kb, registry, figures):
    calc = {"target_id": "formula:house_price", "inputs": [{"name": "area_m2", "number": 70, "flag": None}, {"name": "age_years", "number": 5, "flag": None}]}
    answerer, provider = make(fake_kb, registry, figures, [{"status": "calculate", "answer": "", "evidence_ids": ["formula:house_price"], "calculation": calc}])
    response, trace = answerer.answer("House-price model: 70 m², 5 years old. Price?")
    assert "$179,500" in response.answer and "40 + 2.1 × 70 − 1.5 × 5" in response.answer
    assert response.sources[0].model_dump() == {"section": "3.2 Fitting by Least Squares", "page": 16, "type": "formula", "label": ""}
    assert "formula:house_price" in provider.calls[0][1]  # calculator offered because its chunk was retrieved
    assert trace.outcome == "calculate"


def test_calculation_with_missing_input_explains(fake_kb, registry, figures):
    calc = {"target_id": "formula:house_price", "inputs": [{"name": "area_m2", "number": 70}]}
    answerer, _ = make(fake_kb, registry, figures, [{"status": "calculate", "calculation": calc}])
    response, trace = answerer.answer("Price of a 70 m² house?")
    assert "age_years" in response.answer and response.sources[0].type == "formula"
    assert trace.outcome == "calculate:needs_input"


def test_unknown_or_unretrieved_formula_abstains(fake_kb, registry, figures):
    answerer, _ = make(fake_kb, registry, figures, [{"status": "calculate", "calculation": {"target_id": "formula:softmax", "inputs": []}}])
    assert answerer.answer("softmax of 1,2,3?")[0].answer == ABSTAIN_ANSWER
    calc = {"target_id": "equation:4.1.1", "inputs": [{"name": "z", "number": 1}]}
    answerer, _ = make(fake_kb, registry, figures, [{"status": "calculate", "calculation": calc}], evidence_ids=["text:0001"])
    response, trace = answerer.answer("sigmoid of 1?")
    assert response.answer == ABSTAIN_ANSWER and trace.outcome == "abstain:formula_not_in_evidence"


def test_figure_evaluation(fake_kb, registry, figures):
    request = {"target_id": "figure:7.1.1", "inputs": [{"name": "income_thousands", "number": 50}, {"name": "debt_ratio", "number": 0.5}]}
    answerer, _ = make(fake_kb, registry, figures, [{"status": "evaluate_figure", "figure_evaluation": request}])
    response, _ = answerer.answer("Loan tree: income above 40k, debt ratio 0.5. Approve?")
    assert response.answer.startswith("Decision: Reject")
    assert response.sources[0].label == "Figure 7.1.1"


def test_llm_failure_propagates(fake_kb, registry, figures):
    answerer, _ = make(fake_kb, registry, figures, [LLMError("quota")])
    with pytest.raises(LLMError):
        answerer.answer("anything")


def test_prompt_offers_only_retrieved_tools(fake_kb, registry, figures):
    answerer, provider = make(fake_kb, registry, figures, [{"status": "abstain"}], evidence_ids=["text:0001"])
    answerer.answer("q")
    user = provider.calls[0][1]
    assert "AVAILABLE CALCULATORS:\n(none)" in user and "AVAILABLE FIGURE EVALUATORS:\n(none)" in user
