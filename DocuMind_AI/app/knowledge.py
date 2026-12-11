"""Loading and validating the persisted knowledge base (chunks, FAISS index, manifest)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import BOOK_PAGE_COUNT

REQUIRED_ARTIFACTS = ("manifest.json", "chunks.jsonl", "faiss.index")
SOURCE_TYPES = {"text", "table", "figure", "formula"}


class ArtifactError(RuntimeError):
    """Raised when knowledge-base artifacts are missing, corrupt or inconsistent."""


def read_chunks(path: Path) -> list[dict]:
    chunks: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                chunks.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ArtifactError(f"{path.name} line {number} is not valid JSON: {exc}") from exc
    return chunks


def validate_chunks(chunks: list[dict]) -> None:
    all_ids = {c.get("id") for c in chunks}
    seen: set[str] = set()
    for position, chunk in enumerate(chunks):
        cid = chunk.get("id")
        if not cid or cid in seen:
            raise ArtifactError(f"Chunk {position} has a missing or duplicate id: {cid!r}")
        seen.add(cid)
        if chunk.get("vector_row") != position:
            raise ArtifactError(f"Chunk {cid} vector_row {chunk.get('vector_row')} != position {position}")
        source = chunk.get("source") or {}
        page = source.get("page")
        if not isinstance(page, int) or not 1 <= page <= BOOK_PAGE_COUNT:
            raise ArtifactError(f"Chunk {cid} has invalid source page {page!r}")
        if source.get("type") not in SOURCE_TYPES:
            raise ArtifactError(f"Chunk {cid} has invalid source type {source.get('type')!r}")
        if not source.get("section"):
            raise ArtifactError(f"Chunk {cid} has no section")
        parent = chunk.get("parent_id")
        if parent and parent not in all_ids:
            raise ArtifactError(f"Chunk {cid} references unknown parent {parent}")


@dataclass
class KnowledgeBase:
    manifest: dict
    chunks: list[dict]
    index: Any
    embedder: Any = None
    by_id: dict[str, dict] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.by_id = {chunk["id"]: chunk for chunk in self.chunks}

    @classmethod
    def load(cls, artifacts_dir: Path, with_embedder: bool = True) -> "KnowledgeBase":
        artifacts_dir = Path(artifacts_dir)
        missing = [name for name in REQUIRED_ARTIFACTS if not (artifacts_dir / name).is_file()]
        if missing:
            raise ArtifactError(
                f"Missing knowledge-base artifacts in {artifacts_dir}: {missing}. "
                "Build them with: python -m ingest.build --pdf data/Machine_Learning_Essentials.pdf"
            )
        try:
            manifest = json.loads((artifacts_dir / "manifest.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ArtifactError(f"manifest.json cannot be read: {exc}") from exc
        chunks = read_chunks(artifacts_dir / "chunks.jsonl")

        import faiss

        try:
            index = faiss.read_index(str(artifacts_dir / "faiss.index"))
        except Exception as exc:  # noqa: BLE001 - faiss raises RuntimeError subclasses
            raise ArtifactError(f"faiss.index cannot be read: {exc}") from exc

        cls.validate(manifest, chunks, index)

        embedder = None
        if with_embedder:
            from .embedding import Embedder

            emb = manifest["embedding"]
            embedder = Embedder(emb["model"], revision=emb.get("revision"))
            if embedder.dim != index.d:
                raise ArtifactError(
                    f"Embedding model dimension {embedder.dim} does not match index dimension {index.d}"
                )
        return cls(manifest=manifest, chunks=chunks, index=index, embedder=embedder)

    @staticmethod
    def validate(manifest: dict, chunks: list[dict], index: Any) -> None:
        try:
            expected_chunks = manifest["counts"]["chunks"]
            expected_dim = manifest["embedding"]["dim"]
            expected_ntotal = manifest["index"]["ntotal"]
        except KeyError as exc:
            raise ArtifactError(f"manifest.json is missing key {exc}") from exc
        if expected_chunks != len(chunks):
            raise ArtifactError(f"manifest says {expected_chunks} chunks, chunks.jsonl has {len(chunks)}")
        if index.ntotal != len(chunks) or index.ntotal != expected_ntotal:
            raise ArtifactError(
                f"FAISS index has {index.ntotal} vectors; expected {len(chunks)} (chunks) / {expected_ntotal} (manifest)"
            )
        if index.d != expected_dim:
            raise ArtifactError(f"FAISS dimension {index.d} != manifest dimension {expected_dim}")
        validate_chunks(chunks)

    def source_of(self, chunk_id: str) -> dict:
        return dict(self.by_id[chunk_id]["source"])

    def counts(self) -> dict:
        return dict(self.manifest.get("counts", {}))
