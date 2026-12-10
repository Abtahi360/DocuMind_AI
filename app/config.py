"""Runtime configuration, read from environment variables (and an optional .env)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
# Query instruction documented on the BAAI/bge-small-en-v1.5 model card for
# short-query -> passage retrieval. Passages are embedded without it.
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
BOOK_PAGE_COUNT = 48


def load_dotenv(path: Path | None = None) -> None:
    """Minimal .env loader (avoids an extra dependency). Real env vars win."""
    path = path or PROJECT_ROOT / ".env"
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _int(name: str, default: int) -> int:
    value = os.getenv(name)
    return int(value) if value not in (None, "") else default


def _float(name: str, default: float) -> float:
    value = os.getenv(name)
    return float(value) if value not in (None, "") else default


@dataclass(frozen=True)
class Settings:
    artifacts_dir: Path
    curated_dir: Path
    dense_k: int = 20
    bm25_k: int = 20
    rrf_k: int = 60
    final_k: int = 8
    max_expansions: int = 4
    max_context_chars: int = 16000
    llm_provider: str = "gemini"
    gemini_model: str = DEFAULT_GEMINI_MODEL
    gemini_api_key: str | None = None
    llm_timeout_s: float = 60.0
    llm_max_retries: int = 1

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()
        return cls(
            artifacts_dir=Path(os.getenv("DOCUMIND_ARTIFACTS_DIR", str(PROJECT_ROOT / "artifacts"))),
            curated_dir=Path(os.getenv("DOCUMIND_CURATED_DIR", str(PROJECT_ROOT / "data" / "curated"))),
            dense_k=_int("DOCUMIND_DENSE_K", 20),
            bm25_k=_int("DOCUMIND_BM25_K", 20),
            rrf_k=_int("DOCUMIND_RRF_K", 60),
            final_k=_int("DOCUMIND_FINAL_K", 8),
            max_expansions=_int("DOCUMIND_MAX_EXPANSIONS", 4),
            max_context_chars=_int("DOCUMIND_MAX_CONTEXT_CHARS", 16000),
            llm_provider=os.getenv("LLM_PROVIDER", "gemini").strip().lower(),
            gemini_model=os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip(),
            gemini_api_key=(os.getenv("GEMINI_API_KEY") or "").strip() or None,
            llm_timeout_s=_float("LLM_TIMEOUT_S", 60.0),
            llm_max_retries=_int("LLM_MAX_RETRIES", 1),
        )
