"""Text normalisation shared by ingestion, retrieval and validation.

Two levels are used:

* ``normalize_text`` produces display text: Unicode NFKC, typographic quotes and
  special spaces replaced, and (optionally) space-separated thousands such as
  ``10 000`` joined into ``10000``.
* ``tokens`` / ``compact`` produce a lower-case, accent-free, alphanumeric view
  used for BM25, quote verification and table/figure verification.
"""

from __future__ import annotations

import re
import unicodedata

_CHAR_MAP = {
    "−": "-",  # minus sign
    "‐": "-",
    "‑": "-",
    " ": " ",
    " ": " ",
    " ": " ",
    " ": " ",
    " ": " ",
    "‘": "'",
    "’": "'",
    "“": '"',
    "”": '"',
}

# "10 000" -> "10000", "$2 100" -> "$2100". Only applied to prose, never to
# figure tick labels (where "80 100" are two separate numbers).
_THOUSANDS = re.compile(r"(?<=\d) (?=\d{3}(?!\d))")
_SPACES = re.compile(r"[ \t]+")
_TOKEN = re.compile(r"[a-z0-9]+")
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


_SUPERSCRIPTS = re.compile(r"([⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+)")


def _nfkc_keep_superscripts(text: str) -> str:
    """NFKC everywhere except superscript digits ("m²", "R²" keep their meaning)."""
    parts = _SUPERSCRIPTS.split(text)
    return "".join(p if i % 2 else unicodedata.normalize("NFKC", p) for i, p in enumerate(parts))


def normalize_text(text: str, join_thousands: bool = False) -> str:
    """Return display-normalised text (superscript digits are preserved)."""
    text = _nfkc_keep_superscripts(text)
    text = "".join(_CHAR_MAP.get(ch, ch) for ch in text)
    text = _SPACES.sub(" ", text)
    if join_thousands:
        text = _THOUSANDS.sub("", text)
    return text.strip()


def fold(text: str) -> str:
    """Lower-case, accent-free version of ``text`` (for matching only)."""
    text = normalize_text(text).lower()
    text = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def tokens(text: str) -> list[str]:
    """Alphanumeric tokens of ``text`` after folding."""
    return _TOKEN.findall(fold(text))


def compact(text: str) -> str:
    """Space-joined token string; punctuation-insensitive comparison key."""
    return " ".join(tokens(text))


def numbers(text: str) -> list[float]:
    """All numbers in ``text`` (after joining thousands and dropping commas)."""
    cleaned = unicodedata.normalize("NFKC", normalize_text(text, join_thousands=True)).replace(",", "")
    return [float(m) for m in _NUMBER.findall(cleaned)]
