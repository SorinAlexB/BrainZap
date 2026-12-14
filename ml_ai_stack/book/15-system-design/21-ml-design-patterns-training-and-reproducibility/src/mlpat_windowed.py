"""Windowed Inference: statistics over a sliding window kept as external state (chapter 15.21)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Welford:
    """Running count, mean and sum of squared deviations (M2), updated one value at a time (Welford 1962)."""
    n: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def update(self, x: float) -> None:
        self.n += 1
        d = x - self.mean
        self.mean += d / self.n
        self.m2 += d * (x - self.mean)

    def variance(self, ddof: int = 1) -> float:
        return self.m2 / (self.n - ddof) if self.n > ddof else float("nan")

    def merge(self, other: "Welford") -> "Welford":
        """Combine two accumulators (Chan, Golub and LeVeque 1979) without revisiting the data."""
        if other.n == 0:
            return Welford(self.n, self.mean, self.m2)
        if self.n == 0:
            return Welford(other.n, other.mean, other.m2)
        n = self.n + other.n
        d = other.mean - self.mean
        return Welford(n, self.mean + d * other.n / n, self.m2 + other.m2 + d * d * self.n * other.n / n)


def naive_variance_from_sums(values: np.ndarray) -> float:
    """The textbook shortcut, population variance as E[x^2] - E[x]^2 from running sums. Shown only to fail."""
    s, s2, n = 0.0, 0.0, 0
    for x in values:
        s += x
        s2 += x * x
        n += 1
    return s2 / n - (s / n) ** 2


def make_delay_stream(minutes: int = 600, rate_per_min: float = 2.0, seed: int = 0) -> pd.DataFrame:
    """Poisson arrivals (about `rate_per_min` per minute) of delays that drift upward during the day."""
    rng = np.random.default_rng(seed)
    n = rng.poisson(rate_per_min * minutes)
    t = np.sort(rng.uniform(0, minutes, n))
    delay = rng.normal(10 + 0.02 * t, 3 + 0.004 * t)
    return pd.DataFrame({"t": t, "delay": delay})


def window_state(df: pd.DataFrame, end: float, width: float = 120.0) -> tuple[int, float, float]:
    """(count, mean, sample std) of the events with end - width < t <= end. This is the expensive step."""
    w = df.loc[(df["t"] > end - width) & (df["t"] <= end), "delay"]
    return len(w), float(w.mean()), float(w.std(ddof=1))


@dataclass
class WindowedScorer:
    """Refit statistics every `step` minutes over the last `width` minutes; score each event against the
    latest stored state. `state` is the external store: close time -> (count, mean, std)."""
    width: float = 120.0
    step: float = 10.0
    state: dict[float, tuple[int, float, float]] = field(default_factory=dict)

    def refit(self, df: pd.DataFrame, close: float) -> None:
        self.state[close] = window_state(df, close, self.width)

    def latest(self, t: float) -> tuple[int, float, float]:
        closes = [c for c in self.state if c <= t]
        return self.state[max(closes)]

    def score(self, t: float, value: float) -> float:
        _, mean, std = self.latest(t)
        return (value - mean) / std


class BucketedWindow:
    """O(window / step) memory, independent of the event rate: one Welford accumulator per `step`-minute bucket,
    merged on demand. Exact for windows made of whole buckets."""

    def __init__(self, width: float = 120.0, step: float = 10.0):
        self.width, self.step = width, step
        self.buckets: dict[int, Welford] = {}

    def add(self, t: float, x: float) -> None:
        b = int(np.ceil(t / self.step)) - 1 if t > 0 else 0      # bucket b covers (b*step, (b+1)*step]
        self.buckets.setdefault(b, Welford()).update(x)

    def stats(self, end: float) -> Welford:
        last = int(round(end / self.step)) - 1
        first = last - int(round(self.width / self.step)) + 1
        acc = Welford()
        for b in range(first, last + 1):
            if b in self.buckets:
                acc = acc.merge(self.buckets[b])
        for b in [k for k in self.buckets if k < first]:         # evict buckets that left the window
            del self.buckets[b]
        return acc
