"""Sentence-transformers wrapper used by both ingestion and the API."""

from __future__ import annotations

from typing import Iterable

import numpy as np

from .config import BGE_QUERY_INSTRUCTION


def resolve_revision(model_name: str) -> str | None:
    """Return the Hugging Face commit SHA of ``model_name`` (None if offline)."""
    try:
        from huggingface_hub import model_info

        return model_info(model_name).sha
    except Exception:  # noqa: BLE001 - offline or hub unavailable: not fatal
        return None


class Embedder:
    """Normalised embeddings; cosine similarity == inner product (IndexFlatIP)."""

    def __init__(self, model_name: str, revision: str | None = None, device: str = "cpu"):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.revision = revision
        self.model = SentenceTransformer(model_name, revision=revision, device=device)
        get_dim = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        self.dim = int(get_dim())

    def encode_documents(self, texts: Iterable[str]) -> np.ndarray:
        vectors = self.model.encode(
            list(texts),
            batch_size=32,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype="float32")

    def encode_query(self, text: str) -> np.ndarray:
        vector = self.model.encode(
            [BGE_QUERY_INSTRUCTION + text],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vector, dtype="float32")
