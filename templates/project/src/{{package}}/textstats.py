"""Pure text statistics (domain layer example: no torch, no IO)."""

from __future__ import annotations

from collections.abc import Sequence


def distinct_n(tokens: Sequence[int], n: int = 1) -> float:
    """Fraction of distinct n-grams among all n-grams (0.0 if too short)."""
    if n < 1:
        raise ValueError("n must be >= 1")
    grams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    return len(set(grams)) / len(grams) if grams else 0.0


def mean(values: Sequence[float]) -> float:
    """Arithmetic mean; raises on empty input."""
    if not values:
        raise ValueError("mean of empty sequence")
    return sum(values) / len(values)
