"""Deterministic evaluation of structured figures (currently decision trees).

The tree structure lives in ``data/curated/figures.json`` and was transcribed
from the rendered PDF page (Figure 7.1.1, PDF page 33). Conditions use the
figure's exact wording, e.g. "Debt ratio above 0.45?" is a strict ``>`` test,
so a debt ratio of exactly 0.45 follows the "no" branch.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

Inputs = dict[str, Any]


class FigureEvaluationError(ValueError):
    pass


@dataclass
class FigureEvaluation:
    figure_id: str
    label: str
    decision: str | None
    path: list[str]
    missing: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    source: dict = field(default_factory=dict)

    def explanation(self) -> str:
        if self.decision is None:
            asked = "; ".join(self.missing)
            walked = " → ".join(self.path) if self.path else "the root question"
            return (
                f"{self.label} cannot be completed with the information given. "
                f"Path so far: {walked}. The tree next needs: {asked}."
            )
        verdict = {"Approve": "Approve: the loan is approved.", "Reject": "Reject: the loan is not approved."}.get(
            self.decision, self.decision
        )
        lines = [f"Decision: {verdict}", f"Path through {self.label}: " + " → ".join(self.path) + f" → {self.decision}."]
        lines += [f"Note: {note}" for note in self.notes]
        return "\n".join(lines)


class FigureEvaluator:
    def __init__(self, figures: list[dict]):
        self.figures = {
            fig["id"]: fig for fig in figures if (fig.get("structured") or {}).get("type") == "decision_tree"
        }

    @classmethod
    def from_file(cls, path: Path) -> "FigureEvaluator":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["figures"])

    @property
    def ids(self) -> list[str]:
        return list(self.figures)

    def describe(self, figure_id: str) -> str:
        tree = self.figures[figure_id]["structured"]
        parts = []
        for node in tree["nodes"].values():
            names = [node["condition_id"], node["feature"], *node.get("aliases", [])]
            if node["operator"] == "is_true":
                parts.append(f"'{node['question']}' -> give flag for one of {names}")
            else:
                parts.append(
                    f"'{node['question']}' -> give flag {node['condition_id']} or a number for "
                    f"{node['feature']} ({node.get('unit', '')})"
                )
        return f"{figure_id}: decision tree ({self.figures[figure_id]['label']}). Inputs: " + "; ".join(parts)

    def source(self, figure_id: str) -> dict:
        fig = self.figures[figure_id]
        return {"section": fig["section"], "page": int(fig["page"]), "type": "figure", "label": fig["label"]}

    # ------------------------------------------------------------------ core
    @staticmethod
    def _lookup(inputs: Inputs, names: list[str]) -> Any:
        for name in names:
            if name in inputs and inputs[name] is not None:
                return name, inputs[name]
        return None, None

    def _test(self, node: dict, inputs: Inputs, notes: list[str]) -> tuple[bool | None, str]:
        cid = node["condition_id"]
        if isinstance(inputs.get(cid), bool):
            return inputs[cid], "as stated"
        name, raw = self._lookup(inputs, [node["feature"], *node.get("aliases", [])])
        if raw is None:
            return None, ""
        if node["operator"] == "is_true":
            if isinstance(raw, bool):
                return raw, "as stated"
            if raw in (0, 1, 0.0, 1.0):
                return bool(raw), "as stated"
            raise FigureEvaluationError(f"'{name}' must be yes/no")
        if isinstance(raw, bool):
            raise FigureEvaluationError(f"'{name}' must be a number for '{node['question']}'")
        try:
            value = float(raw)
        except (TypeError, ValueError) as exc:
            raise FigureEvaluationError(f"'{name}' must be a number, got {raw!r}") from exc
        if value < 0:
            raise FigureEvaluationError(f"'{name}' cannot be negative")
        scale_from = node.get("rescale_if_at_least")
        if scale_from is not None and value >= scale_from:
            notes.append(f"{name} = {value:g} was read in base units and divided by {node['rescale_divisor']:g}.")
            value = value / node["rescale_divisor"]
        if node.get("percent_if_above_1") and 1 < value <= 100:
            notes.append(f"{name} = {value:g} was read as a percentage ({value / 100:g}).")
            value = value / 100
        threshold = float(node["threshold"])
        if node["operator"] == ">":
            outcome = value > threshold
            relation = ">" if outcome else "≤"
        else:  # pragma: no cover - only ">" and "is_true" occur in the book
            raise FigureEvaluationError(f"Unsupported operator {node['operator']}")
        return outcome, f"{value:g} {relation} {threshold:g}"

    def evaluate(self, figure_id: str, inputs: Inputs) -> FigureEvaluation:
        if figure_id not in self.figures:
            raise FigureEvaluationError(f"No structured evaluator for {figure_id}")
        fig = self.figures[figure_id]
        tree = fig["structured"]
        inputs = {str(k).strip().lower(): v for k, v in inputs.items()}
        notes: list[str] = []
        path: list[str] = []
        node_id = tree["root"]
        for _ in range(len(tree["nodes"]) + 1):
            if node_id in tree["leaves"]:
                return FigureEvaluation(figure_id, fig["label"], tree["leaves"][node_id], path, [], notes, self.source(figure_id))
            node = tree["nodes"][node_id]
            outcome, detail = self._test(node, inputs, notes)
            if outcome is None:
                return FigureEvaluation(
                    figure_id, fig["label"], None, path, [f"{node['question']} ({node['feature']})"], notes, self.source(figure_id)
                )
            answer = "yes" if outcome else "no"
            path.append(f"{node['question']} {answer}" + (f" ({detail})" if detail and detail != "as stated" else ""))
            node_id = node["yes"] if outcome else node["no"]
        raise FigureEvaluationError(f"Decision tree {figure_id} is malformed (cycle or missing leaf)")
