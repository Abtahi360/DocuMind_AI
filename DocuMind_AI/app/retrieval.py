"""Hybrid retrieval: dense (FAISS) + lexical (BM25) fused with Reciprocal Rank Fusion.

Pipeline for one question:
1. explicit label lookup ("Table 3.5.1", "Figure 7.1.1", "Equation 2.2.1") -> forced evidence
2. dense top-k and BM25 top-k over every chunk (including table-row children)
3. RRF fusion (k=60)
4. row children are mapped to their parent table, duplicates removed, top ``final_k`` kept
5. expansion along curated links (equation <-> worked example, exercise -> model)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from .config import Settings
from .knowledge import KnowledgeBase
from .textnorm import tokens

LABEL_RE = re.compile(
    r"\b(table|figure|fig\.?|equation|eq\.?)\s*\(?\s*((?:\d+|[aA])\.\d+\.\d+)\s*\)?",
    re.IGNORECASE,
)
_PREFIX = {"table": "table", "figure": "figure", "fig": "figure", "equation": "equation", "eq": "equation"}


@dataclass
class RetrievalResult:
    query: str
    fused: list[tuple[str, float]]  # (chunk id, RRF score) before parent mapping
    primary_ids: list[str]  # deduplicated evidence ids in rank order (parents)
    expansion_ids: list[str]
    forced_ids: list[str]
    evidence: list[dict] = field(default_factory=list)

    @property
    def evidence_ids(self) -> list[str]:
        return [chunk["id"] for chunk in self.evidence]


class HybridRetriever:
    def __init__(self, kb: KnowledgeBase, settings: Settings):
        from rank_bm25 import BM25Okapi

        self.kb = kb
        self.settings = settings
        corpus = [tokens(chunk.get("search_text") or chunk["text"]) for chunk in kb.chunks]
        self.bm25 = BM25Okapi(corpus)

    # ----------------------------------------------------------------- stages
    def dense(self, query: str, k: int) -> list[tuple[int, float]]:
        vector = self.kb.embedder.encode_query(query)
        scores, rows = self.kb.index.search(vector, min(k, self.kb.index.ntotal))
        return [(int(r), float(s)) for r, s in zip(rows[0], scores[0]) if r >= 0]

    def lexical(self, query: str, k: int) -> list[tuple[int, float]]:
        query_tokens = tokens(query)
        if not query_tokens:
            return []
        scores = self.bm25.get_scores(query_tokens)
        order = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]

    def forced(self, query: str) -> list[str]:
        found: list[str] = []
        for match in LABEL_RE.finditer(query):
            kind = _PREFIX[match.group(1).lower().rstrip(".")]
            number = match.group(2)
            number = number[0].upper() + number[1:]
            chunk_id = f"{kind}:{number}"
            if chunk_id in self.kb.by_id and chunk_id not in found:
                found.append(chunk_id)
        return found

    def _evidence_id(self, chunk_id: str) -> str:
        chunk = self.kb.by_id[chunk_id]
        return chunk.get("parent_id") or chunk_id

    # ------------------------------------------------------------------ main
    def retrieve(self, query: str) -> RetrievalResult:
        s = self.settings
        fused_scores: dict[int, float] = {}
        for ranking in (self.dense(query, s.dense_k), self.lexical(query, s.bm25_k)):
            for rank, (row, _score) in enumerate(ranking):
                fused_scores[row] = fused_scores.get(row, 0.0) + 1.0 / (s.rrf_k + rank + 1)
        fused = sorted(fused_scores.items(), key=lambda item: -item[1])
        fused_ids = [(self.kb.chunks[row]["id"], score) for row, score in fused]

        forced = self.forced(query)
        primary: list[str] = list(forced)
        for chunk_id, _ in fused_ids:
            evidence_id = self._evidence_id(chunk_id)
            if evidence_id not in primary:
                primary.append(evidence_id)
            if len(primary) >= s.final_k + len(forced):
                break

        expansions: list[str] = []
        for evidence_id in primary:
            for linked in self.kb.by_id[evidence_id].get("links", []):
                linked = self._evidence_id(linked)
                if linked not in primary and linked not in expansions and len(expansions) < s.max_expansions:
                    expansions.append(linked)

        evidence: list[dict] = []
        used = 0
        for evidence_id in primary + expansions:
            chunk = self.kb.by_id[evidence_id]
            size = len(chunk["text"])
            if evidence and used + size > s.max_context_chars and evidence_id not in forced:
                continue
            evidence.append(chunk)
            used += size
        return RetrievalResult(
            query=query,
            fused=fused_ids,
            primary_ids=primary,
            expansion_ids=expansions,
            forced_ids=forced,
            evidence=evidence,
        )
