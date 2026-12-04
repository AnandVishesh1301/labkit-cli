from __future__ import annotations

import pytest

from {{package}}.textstats import distinct_n, mean


@pytest.mark.parametrize(
    ("tokens", "n", "want"),
    [
        ([1, 2, 3, 4], 1, 1.0),
        ([1, 1, 1, 1], 1, 0.25),
        ([1, 2, 1, 2], 2, 2 / 3),
        ([], 1, 0.0),
        ([5], 2, 0.0),
    ],
)
def test_distinct_n_known_values(
    tokens: list[int], n: int, want: float
) -> None:
    assert distinct_n(tokens, n) == pytest.approx(want)


def test_distinct_n_rejects_bad_n() -> None:
    with pytest.raises(ValueError):
        distinct_n([1], 0)


def test_mean_empty_raises() -> None:
    assert mean([1.0, 3.0]) == 2.0
    with pytest.raises(ValueError):
        mean([])
