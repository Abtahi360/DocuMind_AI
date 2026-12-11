"""FastAPI service: POST /ask, GET /health (and the automatic /docs)."""

from __future__ import annotations

import logging
import math
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool

from . import __version__
from .calculators import FormulaRegistry
from .config import Settings
from .figure_evaluator import FigureEvaluator
from .knowledge import ArtifactError, KnowledgeBase
from .llm import LLMError, RateLimitError, make_provider
from .reasoning import Answerer
from .retrieval import HybridRetriever
from .schemas import AskRequest, AskResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("documind.api")


class ServiceState:
    def __init__(self) -> None:
        self.settings: Settings | None = None
        self.kb: KnowledgeBase | None = None
        self.answerer: Answerer | None = None
        self.retriever: HybridRetriever | None = None
        self.llm_configured = False
        self.llm_model: str | None = None


def build_state(settings: Settings, provider=None) -> ServiceState:
    """Load and validate every artifact. Raises ArtifactError with a clear message on failure."""
    state = ServiceState()
    state.settings = settings
    kb = KnowledgeBase.load(settings.artifacts_dir)
    curated = settings.curated_dir
    for name in ("formulas.json", "figures.json"):
        if not (curated / name).is_file():
            raise ArtifactError(f"Missing curated file {curated / name}")
    calculators = FormulaRegistry.from_file(curated / "formulas.json")
    figures = FigureEvaluator.from_file(curated / "figures.json")
    for tool_id in calculators.ids + figures.ids:
        if tool_id not in kb.by_id:
            raise ArtifactError(f"Curated tool {tool_id} has no chunk in the index; rebuild the artifacts")
    retriever = HybridRetriever(kb, settings)
    if provider is None:
        provider = make_provider(settings)
    state.kb = kb
    state.retriever = retriever
    state.llm_configured = provider is not None
    state.llm_model = getattr(provider, "model", None)
    state.answerer = Answerer(kb, retriever, provider, calculators, figures) if provider is not None else None
    if provider is None:
        log.warning("GEMINI_API_KEY is not set: /ask will answer 503 until it is configured")
    return state


def create_app(settings: Settings | None = None, provider=None, state: ServiceState | None = None) -> FastAPI:
    """``state`` lets tests inject a prepared service (no artifacts or model downloads)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if state is not None:
            app.state.service = state
            yield
            return
        resolved = settings or Settings.from_env()
        try:
            app.state.service = build_state(resolved, provider)
        except ArtifactError as exc:
            log.error("Startup failed: %s", exc)
            raise RuntimeError(f"DocuMind AI cannot start: {exc}") from exc
        log.info(
            "Ready: %d chunks, embedding %s, LLM %s",
            len(app.state.service.kb.chunks),
            app.state.service.kb.manifest["embedding"]["model"],
            app.state.service.llm_model or "not configured",
        )
        yield

    app = FastAPI(
        title="DocuMind AI",
        version=__version__,
        description="Question answering over the reference book 'Machine Learning Essentials', with page-level citations.",
        lifespan=lifespan,
    )

    @app.post("/ask", response_model=AskResponse)
    async def ask(body: AskRequest, request: Request) -> AskResponse:
        service: ServiceState = request.app.state.service
        if service.answerer is None:
            raise HTTPException(status_code=503, detail="LLM is not configured: set GEMINI_API_KEY and restart.")
        try:
            response, trace = await run_in_threadpool(service.answerer.answer, body.question)
        except RateLimitError as exc:
            log.error("LLM quota exhausted: %s", exc)
            retry_after = 3600 if exc.daily else int(math.ceil(exc.retry_after_s or 60))
            raise HTTPException(
                status_code=503,
                detail="The language model's usage quota is exhausted. Please retry later.",
                headers={"Retry-After": str(retry_after), "X-LLM-Error": "quota_daily" if exc.daily else "quota_rate"},
            ) from exc
        except LLMError as exc:
            log.error("LLM failure: %s", exc)
            raise HTTPException(status_code=503, detail="The language model is temporarily unavailable. Please retry.") from exc
        log.info("ask outcome=%s retrieved=%s", trace.outcome, trace.retrieved_ids[:8])
        return response

    @app.get("/health")
    async def health(request: Request) -> dict:
        service: ServiceState = request.app.state.service
        manifest = service.kb.manifest
        return {
            "status": "ok",
            "version": __version__,
            "chunks": len(service.kb.chunks),
            "counts": manifest.get("counts", {}),
            "embedding_model": manifest["embedding"]["model"],
            "pdf_sha256": manifest.get("pdf", {}).get("sha256"),
            "llm_configured": service.llm_configured,
            "llm_model": service.llm_model,
        }

    return app


app = create_app()
