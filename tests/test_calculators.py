import re

import pytest

from app.calculators import CalculationError
from conftest import ROOT


def test_registry_loads_book_formulas(registry):
    assert set(registry.ids) == {
        "equation:2.2.1",
        "equation:2.3.1",
        "equation:3.1.1",
        "formula:house_price",
        "equation:4.1.1",
        "formula:odds_multiplier",
        "formula:classification_metrics",
        "formula:mlp_parameters",
    }
    assert registry.source("formula:house_price") == {"section": "3.2 Fitting by Least Squares", "page": 16, "type": "formula", "label": ""}


def test_house_price_benchmark(registry):
    result = registry.run("formula:house_price", {"area_m2": 70, "age_years": 5})
    assert result.values["prediction"] == pytest.approx(179.5)
    assert result.values["prediction_scaled"] == pytest.approx(179500)
    assert "$179,500" in result.result_text
    assert any("40 + 2.1 × 70 − 1.5 × 5" in step for step in result.steps)


def test_house_price_reproduces_book_example_and_residual(registry):
    result = registry.run("formula:house_price", {"area": 100, "age": 20, "actual_price": 235})
    assert result.values["prediction"] == pytest.approx(220)
    assert result.values["residual"] == pytest.approx(15)


def test_house_price_actual_price_in_dollars_is_converted(registry):
    result = registry.run("formula:house_price", {"area_m2": 120, "age_years": 10, "sold_for": 300000})
    assert result.values["prediction"] == pytest.approx(277)
    assert result.values["residual"] == pytest.approx(23)


def test_missing_input_is_reported(registry):
    with pytest.raises(CalculationError) as info:
        registry.run("formula:house_price", {"area_m2": 70})
    assert info.value.missing == ["age_years"]


def test_invalid_input_rejected(registry):
    with pytest.raises(CalculationError):
        registry.run("formula:house_price", {"area_m2": -5, "age_years": 3})
    with pytest.raises(CalculationError):
        registry.run("formula:house_price", {"area_m2": "big", "age_years": 3})


def test_unsupported_formula(registry):
    with pytest.raises(CalculationError):
        registry.run("formula:softmax", {"scores": [1, 2]})


def test_bayes_reproduces_book_and_exercise(registry):
    book = registry.run("equation:2.2.1", {"prevalence": 0.01, "sensitivity": 0.95, "false_positive_rate": 0.05})
    assert book.values["posterior"] == pytest.approx(95 / 590)
    exercise = registry.run("equation:2.2.1", {"prevalence": 10, "sensitivity": 95, "false_positive_rate": 5})
    assert exercise.values["posterior"] == pytest.approx(950 / 1400)
    assert exercise.notes  # percentages were converted and the conversion is explained


def test_classification_metrics_reproduce_book_example(registry):
    r = registry.run("formula:classification_metrics", {"true_positives": 80, "flagged": 120, "actual_positives": 100, "total": 10000})
    assert r.values["accuracy"] == pytest.approx(0.994)
    assert r.values["precision"] == pytest.approx(2 / 3)
    assert r.values["recall"] == pytest.approx(0.8)
    assert r.values["f1"] == pytest.approx(0.7273, abs=1e-4)


def test_exercise_5_1(registry):
    r = registry.run("formula:classification_metrics", {"tp": 95, "flagged": 300, "actual_positives": 100})
    assert r.values["precision"] == pytest.approx(95 / 300)
    assert r.values["recall"] == pytest.approx(0.95)


def test_mlp_parameters(registry):
    assert registry.run("formula:mlp_parameters", {"layer_0": 3, "layer_1": 4, "layer_2": 4, "layer_3": 2}).values["parameters"] == 46
    assert registry.run("formula:mlp_parameters", {"inputs": 4, "hidden_1": 5, "outputs": 3}).values["parameters"] == 43


def test_small_formulas(registry):
    assert registry.run("equation:4.1.1", {"z": 0}).values["probability"] == pytest.approx(0.5)
    assert registry.run("equation:2.3.1", {"old_weight": 2.0, "learning_rate": 0.1, "gradient": 4.0}).values["new_weight"] == pytest.approx(1.6)
    assert registry.run("formula:odds_multiplier", {"weight": 0.4}).values["odds_multiplier"] == pytest.approx(1.4918, abs=1e-3)
    assert registry.run("formula:odds_multiplier", {"weight": -0.7}).values["odds_multiplier"] == pytest.approx(0.4966, abs=1e-3)
    assert registry.run("equation:3.1.1", {"intercept": 3.43, "weight": 1.91, "feature": 10}).values["prediction"] == pytest.approx(22.53)


def test_no_eval_or_exec_in_calculators():
    source = (ROOT / "app" / "calculators.py").read_text(encoding="utf-8")
    assert not re.search(r"(?<![\w.])(eval|exec)\(", source)
