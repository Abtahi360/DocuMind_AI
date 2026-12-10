from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.calculators import FormulaRegistry  # noqa: E402
from app.figure_evaluator import FigureEvaluator  # noqa: E402
from app.knowledge import KnowledgeBase  # noqa: E402
from app.retrieval import RetrievalResult  # noqa: E402

CURATED = ROOT / "data" / "curated"
PDF = Path(os.getenv("DOCUMIND_PDF", str(ROOT / "data" / "Machine_Learning_Essentials.pdf")))
ARTIFACTS = Path(os.getenv("DOCUMIND_ARTIFACTS_DIR", str(ROOT / "artifacts")))


@pytest.fixture(scope="session")
def registry() -> FormulaRegistry:
    return FormulaRegistry.from_file(CURATED / "formulas.json")


@pytest.fixture(scope="session")
def figures() -> FigureEvaluator:
    return FigureEvaluator.from_file(CURATED / "figures.json")


def make_chunk(chunk_id, text, section, page, type_, label="", links=None, kind="paragraph"):
    return {
        "id": chunk_id,
        "kind": kind,
        "title": "",
        "source": {"section": section, "page": page, "type": type_, "label": label},
        "parent_id": None,
        "links": links or [],
        "text": text,
        "search_text": text,
    }


FAKE_CHUNKS = [
    make_chunk(
        "text:0001",
        "Ridge regression adds a penalty proportional to the sum of the squared weights. It shrinks all weights "
        "smoothly towards zero, stabilises the model when features are strongly correlated, but rarely sets any "
        "weight exactly to zero.",
        "3.5 Regularisation",
        17,
        "text",
        kind="term",
    ),
    make_chunk(
        "table:3.5.1",
        "Table 3.5.1: Ordinary, ridge and lasso regression compared.\n- 'Sets weights exactly to zero': "
        "Ordinary least squares = no; Ridge = no; Lasso = yes",
        "3.5 Regularisation",
        18,
        "table",
        "Table 3.5.1",
        kind="table",
    ),
    make_chunk(
        "formula:house_price",
        "House-price linear model: price in thousands of dollars = 40 + 2.1 × area in square metres − 1.5 × age in years.",
        "3.2 Fitting by Least Squares",
        16,
        "formula",
        kind="formula",
    ),
    make_chunk(
        "figure:7.1.1",
        "Figure 7.1.1: A two-level decision tree for loan approval. Root question 'Income above 40k?'.",
        "7.1 Decision Trees",
        33,
        "figure",
        "Figure 7.1.1",
        kind="figure",
    ),
]


class FakeRetriever:
    def __init__(self, kb, evidence_ids=None):
        self.kb = kb
        self.evidence_ids = evidence_ids

    def retrieve(self, query):
        ids = self.evidence_ids or [c["id"] for c in self.kb.chunks]
        evidence = [self.kb.by_id[i] for i in ids]
        return RetrievalResult(query=query, fused=[], primary_ids=ids, expansion_ids=[], forced_ids=[], evidence=evidence)


@pytest.fixture()
def fake_kb() -> KnowledgeBase:
    chunks = [dict(c, vector_row=i) for i, c in enumerate(FAKE_CHUNKS)]
    manifest = {"counts": {"chunks": len(chunks)}, "embedding": {"model": "fake", "dim": 4}, "pdf": {"sha256": "x"}}
    return KnowledgeBase(manifest=manifest, chunks=chunks, index=None)
