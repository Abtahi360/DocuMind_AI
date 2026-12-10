"""Checks on the built knowledge base and real retrieval (skipped until artifacts exist)."""

import pytest

from conftest import ARTIFACTS

pytestmark = pytest.mark.skipif(not (ARTIFACTS / "faiss.index").is_file(), reason="artifacts not built")


@pytest.fixture(scope="module")
def kb():
    from app.knowledge import KnowledgeBase

    return KnowledgeBase.load(ARTIFACTS)


@pytest.fixture(scope="module")
def retriever(kb):
    from app.config import Settings
    from app.retrieval import HybridRetriever

    return HybridRetriever(kb, Settings.from_env())


def test_manifest_consistency(kb):
    assert kb.index.ntotal == len(kb.chunks) == kb.manifest["counts"]["chunks"]
    assert kb.manifest["curation"]["all_verified"] is True
    assert kb.manifest["embedding"]["model"] == "BAAI/bge-small-en-v1.5"


def test_typed_ids_exist(kb):
    for chunk_id in ("table:A.1.1", "table:A.1.1#row2", "figure:7.1.1", "equation:2.2.1", "formula:house_price"):
        assert chunk_id in kb.by_id
    assert kb.by_id["table:A.1.1#row2"]["parent_id"] == "table:A.1.1"


def test_exercise_3_1_linked_to_house_price_model(kb):
    exercise = [c for c in kb.chunks if c.get("label_in_book") == "Exercise 3.1"][0]
    assert "formula:house_price" in exercise["links"]
    assert exercise["id"] in kb.by_id["formula:house_price"]["links"]


@pytest.mark.parametrize(
    "question,expected",
    [
        ("Which algorithms are slow to scale to big data?", "table:A.1.1"),
        ("Loan tree: income above 40k, debt ratio 0.5. Approve?", "figure:7.1.1"),
        ("House-price model: 70 m², 5 years old. Price?", "formula:house_price"),
        ("Does ridge regression set weights to exactly zero?", "table:3.5.1"),
    ],
)
def test_benchmark_retrieval_top5(retriever, question, expected):
    result = retriever.retrieve(question)
    assert expected in result.evidence_ids[:5], result.evidence_ids


def test_label_lookup_forces_evidence(retriever):
    assert retriever.retrieve("What does Table 7.3.1 say about the linear kernel?").evidence_ids[0] == "table:7.3.1"
