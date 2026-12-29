"""Lexical baselines based on sets of normalized word and number tokens."""

from __future__ import annotations

import re
import unicodedata
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Set as AbstractSet

_TOKEN = re.compile(r"[^\W_]+")


def tokenize(text: str) -> set[str]:
    """Return unique Unicode alphanumeric tokens after normalization."""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return set(_TOKEN.findall(normalized))


def token_f1(answer: AbstractSet[str], reference: AbstractSet[str]) -> float:
    """Measure symmetric overlap between generated and reference tokens."""
    denominator = len(answer) + len(reference)
    if denominator == 0:
        return 0.0
    return 2 * len(answer & reference) / denominator


def token_coverage(tokens: AbstractSet[str], evidence: AbstractSet[str]) -> float:
    """Return the share of tokens present in the given evidence."""
    if not tokens:
        return 0.0
    return len(tokens & evidence) / len(tokens)
