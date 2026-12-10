import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.llm import LLMError, StaticProvider
from app.main import ServiceState, create_app
from app.reasoning import ABSTAIN_ANSWER, Answerer
from conftest import FakeRetriever


def client_for(fake_kb, registry, figures, responses, with_llm=True):
    state = ServiceState()
    state.kb = fake_kb
    if with_llm:
        provider = StaticProvider(responses)
        state.answerer = Answerer(fake_kb, FakeRetriever(fake_kb), provider, registry, figures)
        state.llm_configured, state.llm_model = True, provider.model
    return TestClient(create_app(state=state))


def test_ask_contract(fake_kb, registry, figures):
    calc = {"target_id": "formula:house_price", "inputs": [{"name": "area_m2", "number": 70}, {"name": "age_years", "number": 5}]}
    with client_for(fake_kb, registry, figures, [{"status": "calculate", "calculation": calc}]) as client:
        response = client.post("/ask", json={"question": "House-price model: 70 m², 5 years old. Price?"})
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"answer", "sources"}
    assert set(body["sources"][0]) == {"section", "page", "type", "label"}
    assert body["sources"][0] == {"section": "3.2 Fitting by Least Squares", "page": 16, "type": "formula", "label": ""}


def test_abstention_returns_empty_sources(fake_kb, registry, figures):
    with client_for(fake_kb, registry, figures, [{"status": "abstain"}]) as client:
        body = client.post("/ask", json={"question": "Who invented the transformer?"}).json()
    assert body == {"answer": ABSTAIN_ANSWER, "sources": []}


@pytest.mark.parametrize("payload", [{"question": ""}, {"question": "   "}, {}, {"question": None}, {"question": "x" * 2001}, {"q": "hi"}])
def test_invalid_questions_get_422(fake_kb, registry, figures, payload):
    with client_for(fake_kb, registry, figures, []) as client:
        assert client.post("/ask", json=payload).status_code == 422


def test_non_json_body_gets_422(fake_kb, registry, figures):
    with client_for(fake_kb, registry, figures, []) as client:
        assert client.post("/ask", content=b"not json", headers={"content-type": "application/json"}).status_code == 422


def test_llm_error_is_503_not_abstention(fake_kb, registry, figures):
    with client_for(fake_kb, registry, figures, [LLMError("timeout")]) as client:
        response = client.post("/ask", json={"question": "What is ridge regression?"})
    assert response.status_code == 503
    assert "answer" not in response.json()


def test_missing_llm_key_is_503(fake_kb, registry, figures):
    with client_for(fake_kb, registry, figures, [], with_llm=False) as client:
        response = client.post("/ask", json={"question": "What is ridge regression?"})
    assert response.status_code == 503 and "GEMINI_API_KEY" in response.json()["detail"]


def test_health(fake_kb, registry, figures):
    with client_for(fake_kb, registry, figures, []) as client:
        body = client.get("/health").json()
    assert body["status"] == "ok" and body["chunks"] == 4 and body["llm_configured"] is True


def test_openapi_docs_available(fake_kb, registry, figures):
    with client_for(fake_kb, registry, figures, []) as client:
        assert client.get("/docs").status_code == 200
        assert "/ask" in client.get("/openapi.json").json()["paths"]


def test_startup_fails_clearly_without_artifacts(tmp_path):
    settings = Settings(artifacts_dir=tmp_path / "missing", curated_dir=tmp_path)
    app = create_app(settings=settings, provider=StaticProvider([]))
    with pytest.raises(RuntimeError, match="Missing knowledge-base artifacts"):
        with TestClient(app):
            pass


def test_startup_fails_on_corrupt_manifest(tmp_path):
    for name in ("manifest.json", "chunks.jsonl", "faiss.index"):
        (tmp_path / name).write_text("{broken", encoding="utf-8")
    app = create_app(settings=Settings(artifacts_dir=tmp_path, curated_dir=tmp_path), provider=StaticProvider([]))
    with pytest.raises(RuntimeError, match="manifest.json cannot be read"):
        with TestClient(app):
            pass
