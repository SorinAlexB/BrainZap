"""Reference solutions for the chapter 0.5 exercises.

Exercise 1 (why keyword). Every positional argument is swallowed by *values,
so the only way to reach `precision` is by name.

Exercise 2 (the bug). The default dict is created once, when `def` runs, and
shared by every call that does not pass `counts`. The second call keeps adding
to the first call's counts. Fix: default to None and create {} inside.

Exercise 4 (why fit on training data only). The test set stands in for data
you have not seen yet. Computing min and max on it leaks information about it
into preprocessing, and in production you will not have it at all; and the
model was trained on inputs scaled with the training min and max, so new inputs
must be scaled the same way. For a constant training column this solution maps
every value to 0.0; scikit-learn instead uses a span of 1 for constant features
and returns x - min (so 7 becomes 2.0 after fitting on [5, 5]). Either choice
is fine, as long as it is deliberate.
"""
from __future__ import annotations

from collections import deque

from funcs_and_classes import RunningStats


def summarize(*values: float, precision: int = 2, unit: str = "") -> str:
    """min, max and mean of the arguments as one formatted string."""
    if not values:
        raise ValueError("need at least one value")
    mean = sum(values) / len(values)
    text = f"min={min(values):.{precision}f} max={max(values):.{precision}f} mean={mean:.{precision}f}"
    return f"{text} {unit}" if unit else text


def count_words(words: list[str], counts: dict[str, int] | None = None) -> dict[str, int]:
    """Fixed version: a fresh dict on every call unless one is passed in."""
    if counts is None:
        counts = {}
    for w in words:
        counts[w] = counts.get(w, 0) + 1
    return counts


def windows(seq, size: int):
    """Yield each run of `size` consecutive items as a tuple."""
    if size < 1:
        raise ValueError("size must be at least 1")
    window: deque = deque(maxlen=size)   # keeps only the last `size` items, so it streams
    for item in seq:
        window.append(item)
        if len(window) == size:
            yield tuple(window)


class MinMaxScaler:
    """Scale values to [0, 1] using the min and max seen in fit."""

    def fit(self, values) -> "MinMaxScaler":
        values = list(values)
        if not values:
            raise ValueError("cannot fit on no values")
        self.min_, self.max_ = min(values), max(values)
        return self

    def transform(self, values) -> list[float]:
        span = self.max_ - self.min_
        if span == 0:
            return [0.0 for _ in values]
        return [(v - self.min_) / span for v in values]


def merge(a: RunningStats, b: RunningStats) -> RunningStats:
    """Statistics of the union of both streams (Chan, Golub and LeVeque)."""
    out = RunningStats()
    out.n = a.n + b.n
    if out.n == 0:
        return out
    delta = b.mean - a.mean
    out.mean = a.mean + delta * b.n / out.n
    out._m2 = a._m2 + b._m2 + delta ** 2 * a.n * b.n / out.n
    return out


class MergeableStats(RunningStats):
    """RunningStats that can be combined with `+`."""

    def __add__(self, other: RunningStats) -> "MergeableStats":
        merged = merge(self, other)
        out = MergeableStats()
        out.n, out.mean, out._m2 = merged.n, merged.mean, merged._m2
        return out
