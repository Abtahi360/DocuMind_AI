"""Citation authenticity and evidence-support checks.

Two different guarantees are provided and kept separate:

1. Authenticity: the LLM only returns evidence IDs. Each ID must belong to the
   evidence that was actually supplied for this question; the final ``sources``
   objects are built by the server from the knowledge-base manifest, never by
   the LLM.
2. Support: for a normal answer the LLM must copy a short exact phrase from each
   cited evidence block. The phrase is checked (punctuation/case-insensitive)
   against that block's text. IDs without a verified quote are dropped; if no
   cited block is verified the answer is rejected (abstention). This catches
   citations that are genuine but do not support the claim; it does not prove
   every sentence of the answer is entailed, which is documented as a limitation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .schemas import Source, SupportQuote
from .textnorm import compact, numbers

MIN_QUOTE_TOKENS = 3


@dataclass
class SupportReport:
    verified_ids: list[str] = field(default_factory=list)
    unverified_ids: list[str] = field(default_factory=list)
    rejected_quotes: list[dict] = field(default_factory=list)
    unsupported_numbers: list[float] = field(default_factory=list)


def filter_evidence_ids(ids: list[str], supplied_ids: list[str]) -> tuple[list[str], list[str]]:
    """Keep IDs that were supplied (order preserved, duplicates removed)."""
    supplied = set(supplied_ids)
    valid: list[str] = []
    invalid: list[str] = []
    for chunk_id in ids:
        if chunk_id in supplied:
            if chunk_id not in valid:
                valid.append(chunk_id)
        else:
            invalid.append(chunk_id)
    return valid, invalid


def quote_supported(quote: str, evidence_text: str) -> bool:
    quote_key = compact(quote)
    if len(quote_key.split()) < MIN_QUOTE_TOKENS:
        return False
    return quote_key in compact(evidence_text)


def check_support(cited_ids: list[str], quotes: list[SupportQuote], evidence_by_id: dict[str, dict]) -> SupportReport:
    report = SupportReport()
    for chunk_id in cited_ids:
        text = evidence_by_id[chunk_id]["text"]
        own = [q for q in quotes if q.evidence_id == chunk_id]
        if any(quote_supported(q.quote, text) for q in own):
            report.verified_ids.append(chunk_id)
        else:
            report.unverified_ids.append(chunk_id)
            report.rejected_quotes.extend({"evidence_id": chunk_id, "quote": q.quote} for q in own)
    return report


def unsupported_numbers(answer: str, cited_texts: list[str]) -> list[float]:
    """Numbers in the answer that appear in none of the cited texts (diagnostic)."""
    available = set()
    for text in cited_texts:
        for value in numbers(text):
            available.add(round(value, 6))
            available.add(round(value / 100, 6))
            available.add(round(value * 100, 6))
    missing = []
    for value in numbers(answer):
        if round(value, 6) not in available and round(abs(value), 6) not in available:
            missing.append(value)
    return missing


def build_sources(chunk_ids: list[str], by_id: dict[str, dict]) -> list[Source]:
    """Manifest-backed source objects, validated by Pydantic and de-duplicated."""
    sources: list[Source] = []
    seen: set[tuple] = set()
    for chunk_id in chunk_ids:
        if chunk_id not in by_id:
            continue
        source = Source(**by_id[chunk_id]["source"])
        key = (source.section, source.page, source.type, source.label)
        if key not in seen:
            seen.add(key)
            sources.append(source)
    return sources


def dedupe_sources(sources: list[Source]) -> list[Source]:
    out: list[Source] = []
    seen: set[tuple] = set()
    for source in sources:
        key = (source.section, source.page, source.type, source.label)
        if key not in seen:
            seen.add(key)
            out.append(source)
    return out
