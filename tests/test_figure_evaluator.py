import pytest

from app.figure_evaluator import FigureEvaluationError

TREE = "figure:7.1.1"


def decide(figures, **inputs):
    return figures.evaluate(TREE, inputs)


def test_benchmark_income_above_40k_debt_0_5_is_rejected(figures):
    result = decide(figures, income_thousands=50, debt_ratio=0.5)
    assert result.decision == "Reject"
    assert "Debt ratio above 0.45? yes" in " ".join(result.path)
    assert result.source == {"section": "7.1 Decision Trees", "page": 33, "type": "figure", "label": "Figure 7.1.1"}


def test_income_exactly_40k_is_not_above(figures):
    assert decide(figures, income_thousands=40, has_guarantor=True).decision == "Approve"
    assert decide(figures, income_thousands=40, has_guarantor=False).decision == "Reject"


def test_income_just_above_40k_uses_debt_branch(figures):
    assert decide(figures, income_thousands=40.01, debt_ratio=0.30).decision == "Approve"


def test_debt_ratio_exactly_0_45_is_not_above(figures):
    assert decide(figures, income_thousands=60, debt_ratio=0.45).decision == "Approve"
    assert decide(figures, income_thousands=60, debt_ratio=0.4501).decision == "Reject"


def test_units_are_normalised(figures):
    assert decide(figures, income=60000, debt_ratio=50).decision == "Reject"  # dollars and percent
    result = decide(figures, income=60000, debt_ratio=30)
    assert result.decision == "Approve"
    assert result.notes


def test_missing_guarantor_information_is_reported(figures):
    result = decide(figures, income_thousands=30)
    assert result.decision is None
    assert "Has guarantor?" in result.missing[0]
    assert "cannot be completed" in result.explanation()


def test_missing_debt_ratio_is_reported(figures):
    result = decide(figures, income_thousands=55)
    assert result.decision is None and "Debt ratio" in result.missing[0]


def test_condition_flags(figures):
    assert decide(figures, income_above_40k=True, debt_ratio_above_0_45=False).decision == "Approve"
    assert decide(figures, income_above_40k=False, has_guarantor=False).decision == "Reject"


def test_invalid_inputs(figures):
    with pytest.raises(FigureEvaluationError):
        decide(figures, income_thousands=-1)
    with pytest.raises(FigureEvaluationError):
        decide(figures, income_thousands=60, debt_ratio="high")
    with pytest.raises(FigureEvaluationError):
        figures.evaluate("figure:5.3.1", {})


def test_only_decision_trees_are_evaluable(figures):
    assert figures.ids == [TREE]
