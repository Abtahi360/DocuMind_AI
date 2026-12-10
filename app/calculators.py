"""Deterministic calculators for formulas and numerical models printed in the book.

Rules:
* Coefficients and formula metadata come from ``data/curated/formulas.json``
  (transcribed from the PDF and verified), never from the LLM.
* Each formula has a dedicated evaluator function; there is no ``eval``/``exec``.
* Inputs are validated (presence, type, range). Missing inputs raise
  ``CalculationError`` listing what is needed.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

Inputs = dict[str, Any]


class CalculationError(ValueError):
    def __init__(self, message: str, missing: list[str] | None = None):
        super().__init__(message)
        self.missing = list(missing or [])


@dataclass
class CalcResult:
    formula_id: str
    title: str
    result_text: str
    steps: list[str]
    values: dict[str, float]
    source: dict
    notes: list[str] = field(default_factory=list)

    def explanation(self) -> str:
        lines = [self.result_text, "", "Working (computed in Python with the book's formula):"]
        lines += [f"  {step}" for step in self.steps]
        lines += [f"Note: {note}" for note in self.notes]
        return "\n".join(lines)


# ------------------------------------------------------------------ helpers


def fmt(value: float, digits: int = 4) -> str:
    """Readable number: thousands separators, no trailing zeros."""
    if abs(value - round(value)) < 1e-9:
        return f"{int(round(value)):,}"
    text = f"{value:,.{digits}f}".rstrip("0").rstrip(".")
    return text


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


class _Reader:
    """Reads named inputs with aliases, range checks and unit notes."""

    def __init__(self, inputs: Inputs):
        self.inputs = {str(k).strip().lower(): v for k, v in inputs.items()}
        self.notes: list[str] = []
        self.missing: list[str] = []

    def _lookup(self, name: str, aliases: tuple[str, ...]) -> Any:
        for key in (name, *aliases):
            if key in self.inputs and self.inputs[key] is not None:
                return self.inputs[key]
        return None

    def number(
        self,
        name: str,
        *aliases: str,
        required: bool = True,
        minimum: float | None = None,
        maximum: float | None = None,
        strictly_positive: bool = False,
    ) -> float | None:
        raw = self._lookup(name, aliases)
        if raw is None:
            if required:
                self.missing.append(name)
            return None
        if isinstance(raw, bool):
            raise CalculationError(f"Input '{name}' must be a number, got a yes/no value")
        try:
            value = float(raw)
        except (TypeError, ValueError) as exc:
            raise CalculationError(f"Input '{name}' must be a number, got {raw!r}") from exc
        if math.isnan(value) or math.isinf(value):
            raise CalculationError(f"Input '{name}' must be a finite number")
        if strictly_positive and value <= 0:
            raise CalculationError(f"Input '{name}' must be greater than zero (got {fmt(value)})")
        if minimum is not None and value < minimum:
            raise CalculationError(f"Input '{name}' must be at least {fmt(minimum)} (got {fmt(value)})")
        if maximum is not None and value > maximum:
            raise CalculationError(f"Input '{name}' must be at most {fmt(maximum)} (got {fmt(value)})")
        return value

    def probability(self, name: str, *aliases: str, required: bool = True) -> float | None:
        value = self.number(name, *aliases, required=required, minimum=0, maximum=100)
        if value is None:
            return None
        if value > 1:
            self.notes.append(f"{name} = {fmt(value)} was read as a percentage ({fmt(value)}% = {fmt(value / 100)}).")
            value /= 100
        return value

    def count(self, name: str, *aliases: str, required: bool = True) -> float | None:
        value = self.number(name, *aliases, required=required, minimum=0, maximum=1e12)
        return value

    def finish(self, what: str) -> None:
        if self.missing:
            raise CalculationError(f"Missing input(s) for {what}: {', '.join(self.missing)}", self.missing)


# --------------------------------------------------------------- evaluators


def _linear_model(spec: dict, inputs: Inputs) -> tuple[list[str], dict, str, list[str]]:
    """House-price style linear model with coefficients from formulas.json."""
    params = spec["parameters"]
    reader = _Reader(inputs)
    feature_values: dict[str, float] = {}
    for feature in params["features"]:
        feature_values[feature["name"]] = reader.number(
            feature["name"],
            *feature.get("aliases", []),
            minimum=feature.get("minimum"),
            maximum=feature.get("maximum"),
        )
    actual = reader.number(
        "actual_price_thousands", *params.get("actual_aliases", []), required=False, strictly_positive=True
    )
    reader.finish(spec["title"])

    intercept = float(params["intercept"])
    unit = params["output_unit"]
    symbolic = f"{fmt(intercept)}"
    substituted = f"{fmt(intercept)}"
    evaluated = f"{fmt(intercept)}"
    total = intercept
    for feature in params["features"]:
        weight = float(feature["weight"])
        value = feature_values[feature["name"]]
        sign = "+" if weight >= 0 else "−"
        symbolic += f" {sign} {fmt(abs(weight))} × {feature['symbol']}"
        substituted += f" {sign} {fmt(abs(weight))} × {fmt(value)}"
        evaluated += f" {sign} {fmt(abs(weight * value))}"
        total += weight * value
    scale = float(params.get("output_scale", 1))
    steps = [
        f"Model from the book: {params['output_name']} = {symbolic}  ({unit})",
        f"{params['output_name']} = {substituted}",
        f"{' ' * len(params['output_name'])} = {evaluated}",
        f"{' ' * len(params['output_name'])} = {fmt(total)} {unit}"
        + (f" = ${fmt(total * scale)}" if scale != 1 else ""),
    ]
    values = {"prediction": total}
    if scale != 1:
        values["prediction_scaled"] = total * scale
    result = f"Predicted {params['output_name']}: {fmt(total)} {unit}" + (
        f" (${fmt(total * scale)})." if scale != 1 else "."
    )
    if actual is not None:
        if scale != 1 and actual > 1000:
            reader.notes.append(f"actual price {fmt(actual)} was read as dollars and converted to {fmt(actual / scale)} {unit}.")
            actual = actual / scale
        residual = actual - total
        steps.append(f"residual = actual − predicted = {fmt(actual)} − {fmt(total)} = {'+' if residual >= 0 else ''}{fmt(residual)} {unit}")
        values["residual"] = residual
        result += f" Residual (actual − predicted): {'+' if residual >= 0 else ''}{fmt(residual)} {unit}."
    return steps, values, result, reader.notes


def _single_feature_linear(spec: dict, inputs: Inputs):
    reader = _Reader(inputs)
    intercept = reader.number("intercept", "bias")
    weight = reader.number("weight", "coefficient", "slope")
    feature = reader.number("feature", "x", "feature_value")
    reader.finish(spec["title"])
    value = intercept + weight * feature
    steps = [
        "predicted value = intercept + weight × feature   (Equation 3.1.1)",
        f"= {fmt(intercept)} + {fmt(weight)} × {fmt(feature)}",
        f"= {fmt(intercept)} + {fmt(weight * feature)} = {fmt(value)}",
    ]
    return steps, {"prediction": value}, f"Predicted value: {fmt(value)}.", reader.notes


def _gradient_descent_step(spec: dict, inputs: Inputs):
    reader = _Reader(inputs)
    old = reader.number("old_weight", "weight", "old", "current_weight")
    rate = reader.number("learning_rate", "lr", "eta", strictly_positive=True)
    grad = reader.number("gradient", "grad")
    reader.finish(spec["title"])
    new = old - rate * grad
    steps = [
        "new weights = old weights − learning rate × gradient   (Equation 2.3.1)",
        f"= {fmt(old)} − {fmt(rate)} × {fmt(grad)}",
        f"= {fmt(old)} − {fmt(rate * grad)} = {fmt(new)}",
    ]
    return steps, {"new_weight": new}, f"New weight: {fmt(new)}.", reader.notes


def _sigmoid(spec: dict, inputs: Inputs):
    reader = _Reader(inputs)
    z = reader.number("z", "score", "x", minimum=-1000, maximum=1000)
    reader.finish(spec["title"])
    value = 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))
    steps = [
        "sigmoid(z) = 1 / (1 + e^(−z))   (Equation 4.1.1)",
        f"= 1 / (1 + e^(−({fmt(z)})))",
        f"= {fmt(value, 4)}",
    ]
    return steps, {"probability": value}, f"sigmoid({fmt(z)}) = {fmt(value, 4)}.", reader.notes


def _odds_multiplier(spec: dict, inputs: Inputs):
    reader = _Reader(inputs)
    weight = reader.number("weight", "coefficient", "w", minimum=-50, maximum=50)
    units = reader.number("feature_increase", "units", "increase", required=False, minimum=-1000, maximum=1000)
    reader.finish(spec["title"])
    units = 1.0 if units is None else units
    change = weight * units
    multiplier = math.exp(change)
    steps = [
        "The weighted score is the log-odds, and log-odds = natural logarithm of the odds (p.20).",
        f"Raising the feature by {fmt(units)} unit(s) adds {fmt(weight)} × {fmt(units)} = {fmt(change)} to the log-odds (p.21).",
        f"Odds multiplier = e^({fmt(change)}) = {fmt(multiplier, 3)}",
    ]
    result = f"The odds are multiplied by about {fmt(multiplier, 2)}."
    return steps, {"odds_multiplier": multiplier}, result, reader.notes


def _bayes_test(spec: dict, inputs: Inputs):
    reader = _Reader(inputs)
    prevalence = reader.probability("prevalence", "prior", "base_rate", "disease_rate")
    sensitivity = reader.probability("sensitivity", "detection_rate", "true_positive_rate", "likelihood")
    false_pos = reader.probability("false_positive_rate", "false_alarm_rate", "fpr")
    population = reader.number("population", "people", required=False, strictly_positive=True, maximum=1e12)
    reader.finish(spec["title"])
    population = 10000.0 if population is None else population
    ill = population * prevalence
    true_pos = ill * sensitivity
    healthy = population - ill
    false_alarm = healthy * false_pos
    positives = true_pos + false_alarm
    if positives <= 0:
        raise CalculationError("No positive test results: the posterior probability is undefined.")
    posterior = true_pos / positives
    steps = [
        "Method of the book's medical-test example (Bayes' theorem, Equation 2.2.1):",
        f"Out of {fmt(population)} people, {fmt(ill)} are ill ({pct(prevalence)}) and {fmt(true_pos)} of them test positive ({pct(sensitivity)}).",
        f"Of the {fmt(healthy)} healthy people, {fmt(false_alarm)} also test positive ({pct(false_pos)}).",
        f"So of the {fmt(positives)} positive results, {fmt(true_pos)} are true cases: {fmt(true_pos)} / {fmt(positives)} = {pct(posterior)}.",
    ]
    result = f"About {pct(posterior)} of positive results are true cases."
    return steps, {"posterior": posterior}, result, reader.notes


def _classification_metrics(spec: dict, inputs: Inputs):
    reader = _Reader(inputs)
    tp = reader.count("true_positives", "tp", "correctly_flagged", "true_positives_flagged")
    fp = reader.count("false_positives", "fp", required=False)
    flagged = reader.count("flagged", "predicted_positives", "alarms", required=False)
    fn = reader.count("false_negatives", "fn", "missed", required=False)
    actual_pos = reader.count("actual_positives", "positives", "total_positives", required=False)
    tn = reader.count("true_negatives", "tn", required=False)
    total = reader.count("total", "total_cases", "population", "n", required=False)
    reader.finish(spec["title"])

    steps: list[str] = []
    if fp is None and flagged is not None:
        if flagged < tp:
            raise CalculationError("flagged cannot be smaller than true_positives")
        fp = flagged - tp
        steps.append(f"FP = flagged − TP = {fmt(flagged)} − {fmt(tp)} = {fmt(fp)}")
    if fn is None and actual_pos is not None:
        if actual_pos < tp:
            raise CalculationError("actual_positives cannot be smaller than true_positives")
        fn = actual_pos - tp
        steps.append(f"FN = actual positives − TP = {fmt(actual_pos)} − {fmt(tp)} = {fmt(fn)}")
    if tn is None and total is not None and fp is not None and fn is not None:
        tn = total - tp - fp - fn
        if tn < 0:
            raise CalculationError("total is smaller than TP + FP + FN")
        steps.append(f"TN = total − TP − FP − FN = {fmt(total)} − {fmt(tp)} − {fmt(fp)} − {fmt(fn)} = {fmt(tn)}")

    values: dict[str, float] = {}
    parts: list[str] = []
    if fp is not None and tp + fp > 0:
        values["precision"] = tp / (tp + fp)
        steps.append(f"Precision = TP / (TP + FP) = {fmt(tp)} / {fmt(tp + fp)} = {pct(values['precision'])}")
        parts.append(f"precision {pct(values['precision'])}")
    if fn is not None and tp + fn > 0:
        values["recall"] = tp / (tp + fn)
        steps.append(f"Recall = TP / (TP + FN) = {fmt(tp)} / {fmt(tp + fn)} = {pct(values['recall'])}")
        parts.append(f"recall {pct(values['recall'])}")
    if tn is not None and fp is not None and tn + fp > 0:
        values["specificity"] = tn / (tn + fp)
        steps.append(f"Specificity = TN / (TN + FP) = {fmt(tn)} / {fmt(tn + fp)} = {pct(values['specificity'])}")
        parts.append(f"specificity {pct(values['specificity'])}")
    if tn is not None and fp is not None and fn is not None:
        all_cases = tp + tn + fp + fn
        if all_cases > 0:
            values["accuracy"] = (tp + tn) / all_cases
            steps.append(f"Accuracy = (TP + TN) / all = ({fmt(tp)} + {fmt(tn)}) / {fmt(all_cases)} = {pct(values['accuracy'])}")
            parts.insert(0, f"accuracy {pct(values['accuracy'])}")
    if "precision" in values and "recall" in values and values["precision"] + values["recall"] > 0:
        p, r = values["precision"], values["recall"]
        values["f1"] = 2 * p * r / (p + r)
        steps.append(f"F1 = harmonic mean of precision and recall = 2 × P × R / (P + R) = {pct(values['f1'])}")
        parts.append(f"F1 {pct(values['f1'])}")
    if not values:
        raise CalculationError(
            "Not enough counts to compute any measure",
            ["false_positives (or flagged)", "false_negatives (or actual_positives)"],
        )
    result = "Results: " + ", ".join(parts) + "."
    return steps, values, result, reader.notes


def _mlp_parameter_count(spec: dict, inputs: Inputs):
    reader = _Reader(inputs)
    named = sorted(
        ((int(key.split("_")[1]), value) for key, value in reader.inputs.items() if key.startswith("layer_") and key.split("_")[1].isdigit()),
        key=lambda item: item[0],
    )
    sizes: list[float] = [value for _, value in named if value is not None]
    if not sizes:
        inputs_n = reader.number("inputs", "input_units", required=False)
        hidden = sorted(
            ((int(key.split("_")[1]), value) for key, value in reader.inputs.items() if key.startswith("hidden_") and key.split("_")[1].isdigit()),
            key=lambda item: item[0],
        )
        outputs_n = reader.number("outputs", "output_units", required=False)
        sizes = [v for v in [inputs_n, *[value for _, value in hidden], outputs_n] if v is not None]
    if len(sizes) < 2:
        raise CalculationError("Need the number of units in every layer (at least inputs and outputs)", ["layer_0", "layer_1"])
    clean: list[int] = []
    for size in sizes:
        try:
            size_f = float(size)
        except (TypeError, ValueError) as exc:
            raise CalculationError(f"Layer size {size!r} is not a number") from exc
        if size_f < 1 or size_f > 1e6 or abs(size_f - round(size_f)) > 1e-9:
            raise CalculationError(f"Layer size {size!r} must be a positive whole number")
        clean.append(int(round(size_f)))
    steps = ["Every arrow (connection) carries one weight and every non-input unit has one bias (Figure 8.1.1, Definition 8.1.1)."]
    total = 0
    for a, b in zip(clean, clean[1:]):
        layer_total = a * b + b
        total += layer_total
        steps.append(f"{a} → {b}: {a} × {b} weights + {b} biases = {layer_total}")
    steps.append(f"Total = {total} parameters")
    return steps, {"parameters": float(total)}, f"The network has {total} parameters (weights and biases).", reader.notes


EVALUATORS: dict[str, Callable[[dict, Inputs], tuple]] = {
    "linear_model": _linear_model,
    "single_feature_linear": _single_feature_linear,
    "gradient_descent_step": _gradient_descent_step,
    "sigmoid": _sigmoid,
    "odds_multiplier": _odds_multiplier,
    "bayes_test": _bayes_test,
    "classification_metrics": _classification_metrics,
    "mlp_parameter_count": _mlp_parameter_count,
}


# ----------------------------------------------------------------- registry


class FormulaRegistry:
    """Formula specs from formulas.json bound to their evaluator functions."""

    def __init__(self, formulas: list[dict]):
        self.specs: dict[str, dict] = {}
        for spec in formulas:
            evaluator = spec.get("evaluator")
            if evaluator is None:
                continue  # documented in the book but not computable from the book alone
            if evaluator not in EVALUATORS:
                raise ValueError(f"Formula {spec['id']} names unknown evaluator {evaluator!r}")
            self.specs[spec["id"]] = spec

    @classmethod
    def from_file(cls, path: Path) -> "FormulaRegistry":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["formulas"])

    @property
    def ids(self) -> list[str]:
        return list(self.specs)

    def describe(self, formula_id: str) -> str:
        spec = self.specs[formula_id]
        inputs = "; ".join(
            f"{item['name']} ({item.get('unit', '')}{', optional' if not item.get('required', True) else ''})"
            for item in spec.get("inputs", [])
        )
        return f"{formula_id}: {spec['title']} — {spec['original']}. Inputs: {inputs}"

    def source(self, formula_id: str) -> dict:
        spec = self.specs[formula_id]
        return {"section": spec["section"], "page": int(spec["page"]), "type": "formula", "label": ""}

    def run(self, formula_id: str, inputs: Inputs) -> CalcResult:
        if formula_id not in self.specs:
            raise CalculationError(f"Unsupported formula: {formula_id}")
        spec = self.specs[formula_id]
        steps, values, result, notes = EVALUATORS[spec["evaluator"]](spec, inputs)
        return CalcResult(
            formula_id=formula_id,
            title=spec["title"],
            result_text=result,
            steps=steps,
            values=values,
            source=self.source(formula_id),
            notes=list(notes),
        )
