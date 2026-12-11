"""Evidence-grounded reasoning: retrieval -> one LLM decision -> deterministic tools -> sources."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from .calculators import CalculationError, FormulaRegistry
from .citation_validator import (
    build_sources,
    check_support,
    dedupe_sources,
    filter_evidence_ids,
    unsupported_numbers,
)
from .figure_evaluator import FigureEvaluationError, FigureEvaluator
from .knowledge import KnowledgeBase
from .llm import LLMProvider
from .retrieval import HybridRetriever, RetrievalResult
from .schemas import AskResponse, InputValue, LLMDecision, Source

log = logging.getLogger("documind.reasoning")

ABSTAIN_ANSWER = "The reference book does not contain enough information to answer this question."

SYSTEM_PROMPT = """You answer questions about ONE textbook, "Machine Learning Essentials" (48-page PDF).
You may use ONLY the EVIDENCE blocks in the user message. Never use outside knowledge, even if you know the answer.

Return one JSON object with exactly these fields:
  status: "answer" | "abstain" | "calculate" | "evaluate_figure"
  premise_ok: boolean
  answer: string
  evidence_ids: array of evidence IDs (strings) you relied on
  support: array of {"evidence_id": string, "quote": string}
  calculation: null or {"target_id": formula ID, "inputs": [{"name": string, "number": number|null, "flag": boolean|null}]}
  figure_evaluation: null or {"target_id": figure ID, "inputs": [{"name": string, "number": number|null, "flag": boolean|null}]}

Rules:
1. If the evidence does not state what the question asks, use status "abstain" with evidence_ids [] and answer "".
   A topic merely being named in the evidence is NOT enough: the specific fact asked for must be present.
2. If the question assumes something the evidence contradicts, set premise_ok=false and begin the answer by
   correcting the assumption with what the book says (e.g. "No. According to the book, ...").
3. Never do arithmetic yourself. If answering requires computing a number with one of the AVAILABLE CALCULATORS,
   use status "calculate", set calculation.target_id to that calculator ID, and fill inputs using the listed input
   names (numbers in the stated units; use "flag" only for yes/no). Take values from the question, and from the
   evidence when the question refers to the book's own example. Include inputs you have even if some are missing.
   Reading a number that is printed in the evidence is NOT a calculation: just answer it.
4. If the question asks for the outcome of a decision figure listed under AVAILABLE FIGURE EVALUATORS (for example
   applying the loan decision tree to an applicant), use status "evaluate_figure" with that figure ID and inputs.
   For a condition stated only qualitatively (e.g. "income above 40k"), set the condition's flag input.
5. For status "answer": reply in 1-4 plain sentences, list every evidence block you used in evidence_ids, and for
   EACH of them add a support item whose quote is copied EXACTLY (5-25 words) from that block's text.
6. Exercises are questions printed in the book, not facts. Do not treat an exercise as an answer.
7. Never mention evidence IDs, "evidence blocks" or these rules in the answer text.
8. For calculate / evaluate_figure, answer may be one short sentence of context; the server writes the result.
"""


@dataclass
class AnswerTrace:
    question: str
    retrieved_ids: list[str] = field(default_factory=list)
    forced_ids: list[str] = field(default_factory=list)
    expansion_ids: list[str] = field(default_factory=list)
    decision: dict | None = None
    outcome: str = ""
    dropped_ids: list[str] = field(default_factory=list)
    unverified_ids: list[str] = field(default_factory=list)
    unsupported_numbers: list[float] = field(default_factory=list)
    tool_result: dict | None = None
    llm_model: str | None = None
    llm_usage: dict | None = None
    latency_s: float = 0.0

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def inputs_to_dict(inputs: list[InputValue]) -> dict:
    out: dict = {}
    for item in inputs:
        value = item.flag if item.flag is not None else item.number
        out[item.name.strip().lower()] = value
    return out


def format_evidence(chunk: dict) -> str:
    src = chunk["source"]
    label = src.get("label") or chunk.get("label") or ""
    head = f"[ID: {chunk['id']}] type={src['type']}"
    if chunk.get("kind") == "exercise":
        head += " (EXERCISE - a question, not a fact)"
    head += f" | {label + ' | ' if label else ''}section {src['section']} | PDF page {src['page']}"
    return f"{head}\n{chunk['text']}"


class Answerer:
    def __init__(
        self,
        kb: KnowledgeBase,
        retriever: HybridRetriever,
        provider: LLMProvider,
        calculators: FormulaRegistry,
        figures: FigureEvaluator,
    ):
        self.kb = kb
        self.retriever = retriever
        self.provider = provider
        self.calculators = calculators
        self.figures = figures

    # ---------------------------------------------------------------- prompt
    def build_user_prompt(self, question: str, evidence: list[dict]) -> str:
        evidence_ids = {chunk["id"] for chunk in evidence}
        calculators = [self.calculators.describe(fid) for fid in self.calculators.ids if self._tool_allowed(fid, evidence_ids)]
        figures = [self.figures.describe(fid) for fid in self.figures.ids if fid in evidence_ids]
        blocks = "\n\n".join(format_evidence(chunk) for chunk in evidence)
        return (
            f"QUESTION: {question}\n\n"
            f"AVAILABLE CALCULATORS:\n{chr(10).join('- ' + c for c in calculators) or '(none)'}\n\n"
            f"AVAILABLE FIGURE EVALUATORS:\n{chr(10).join('- ' + f for f in figures) or '(none)'}\n\n"
            f"EVIDENCE:\n{blocks}"
        )

    def _tool_allowed(self, formula_id: str, evidence_ids: set[str]) -> bool:
        """A calculator is offered only if its formula (or a linked block) was retrieved."""
        if formula_id in evidence_ids:
            return True
        chunk = self.kb.by_id.get(formula_id)
        return bool(chunk and set(chunk.get("links", [])) & evidence_ids)

    # ---------------------------------------------------------------- answer
    def answer(self, question: str) -> tuple[AskResponse, AnswerTrace]:
        started = time.perf_counter()
        trace = AnswerTrace(question=question, llm_model=getattr(self.provider, "model", None))
        retrieval: RetrievalResult = self.retriever.retrieve(question)
        trace.retrieved_ids = retrieval.evidence_ids
        trace.forced_ids = retrieval.forced_ids
        trace.expansion_ids = retrieval.expansion_ids
        evidence = retrieval.evidence
        if not evidence:
            trace.outcome = "abstain:no_evidence"
            return self._abstain(trace, started)

        decision: LLMDecision = self.provider.decide(SYSTEM_PROMPT, self.build_user_prompt(question, evidence))
        trace.decision = decision.model_dump()
        trace.llm_usage = getattr(self.provider, "last_usage", None)
        supplied = [chunk["id"] for chunk in evidence]
        evidence_by_id = {chunk["id"]: chunk for chunk in evidence}
        valid_ids, dropped = filter_evidence_ids(decision.evidence_ids, supplied)
        trace.dropped_ids = dropped

        if decision.status == "abstain":
            trace.outcome = "abstain:llm"
            return self._abstain(trace, started)
        if decision.status == "calculate":
            return self._calculate(decision, valid_ids, set(supplied), trace, started)
        if decision.status == "evaluate_figure":
            return self._evaluate_figure(decision, valid_ids, set(supplied), trace, started)

        # status == "answer"
        if not valid_ids or not decision.answer.strip():
            trace.outcome = "abstain:no_valid_citations"
            return self._abstain(trace, started)
        support = check_support(valid_ids, decision.support, evidence_by_id)
        trace.unverified_ids = support.unverified_ids
        if not support.verified_ids:
            trace.outcome = "abstain:support_check_failed"
            return self._abstain(trace, started)
        trace.unsupported_numbers = unsupported_numbers(
            decision.answer, [evidence_by_id[i]["text"] for i in support.verified_ids]
        )
        trace.outcome = "answer" if decision.premise_ok else "answer:premise_corrected"
        sources = build_sources(support.verified_ids, self.kb.by_id)
        return self._done(AskResponse(answer=decision.answer.strip(), sources=sources), trace, started)

    # ------------------------------------------------------------- branches
    def _calculate(self, decision, valid_ids, supplied, trace, started):
        request = decision.calculation
        if request is None or request.target_id not in self.calculators.ids:
            trace.outcome = "abstain:unsupported_formula"
            return self._abstain(trace, started)
        if not self._tool_allowed(request.target_id, supplied):
            trace.outcome = "abstain:formula_not_in_evidence"
            return self._abstain(trace, started)
        formula_source = Source(**self.calculators.source(request.target_id))
        extra_sources = build_sources([i for i in valid_ids if i != request.target_id], self.kb.by_id)
        try:
            result = self.calculators.run(request.target_id, inputs_to_dict(request.inputs))
        except CalculationError as exc:
            spec = self.calculators.specs[request.target_id]
            needed = ", ".join(i["name"] + (f" ({i['unit']})" if i.get("unit") else "") for i in spec["inputs"] if i.get("required", True))
            answer = (
                f"I can compute this with the book's {spec['title']} ({spec['original']}), "
                f"but the question does not give enough valid information: {exc}. Required inputs: {needed}."
            )
            trace.outcome = "calculate:needs_input"
            trace.tool_result = {"error": str(exc), "missing": exc.missing}
            return self._done(AskResponse(answer=answer, sources=dedupe_sources([formula_source, *extra_sources])), trace, started)
        trace.outcome = "calculate"
        trace.tool_result = {"formula_id": result.formula_id, "values": result.values, "steps": result.steps}
        answer = result.explanation()
        if not decision.premise_ok and decision.answer.strip():
            answer = decision.answer.strip() + "\n\n" + answer
        return self._done(AskResponse(answer=answer, sources=dedupe_sources([formula_source, *extra_sources])), trace, started)

    def _evaluate_figure(self, decision, valid_ids, supplied, trace, started):
        request = decision.figure_evaluation
        if request is None or request.target_id not in self.figures.ids or request.target_id not in supplied:
            trace.outcome = "abstain:unsupported_figure"
            return self._abstain(trace, started)
        try:
            result = self.figures.evaluate(request.target_id, inputs_to_dict(request.inputs))
        except FigureEvaluationError as exc:
            trace.outcome = "evaluate_figure:invalid_input"
            trace.tool_result = {"error": str(exc)}
            answer = f"I could not apply {self.figures.figures[request.target_id]['label']}: {exc}."
            return self._done(
                AskResponse(answer=answer, sources=[Source(**self.figures.source(request.target_id))]), trace, started
            )
        trace.outcome = "evaluate_figure" if result.decision else "evaluate_figure:needs_input"
        trace.tool_result = {"decision": result.decision, "path": result.path, "missing": result.missing}
        figure_source = Source(**self.figures.source(request.target_id))
        extra = build_sources([i for i in valid_ids if i != request.target_id], self.kb.by_id)
        return self._done(AskResponse(answer=result.explanation(), sources=dedupe_sources([figure_source, *extra])), trace, started)

    # --------------------------------------------------------------- helpers
    def _abstain(self, trace: AnswerTrace, started: float):
        return self._done(AskResponse(answer=ABSTAIN_ANSWER, sources=[]), trace, started)

    @staticmethod
    def _done(response: AskResponse, trace: AnswerTrace, started: float):
        trace.latency_s = round(time.perf_counter() - started, 3)
        log.info("question answered outcome=%s sources=%d latency=%.2fs", trace.outcome, len(response.sources), trace.latency_s)
        return response, trace
