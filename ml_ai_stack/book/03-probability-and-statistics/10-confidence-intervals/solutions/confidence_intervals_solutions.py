"""Reference solutions for the chapter 3.10 exercises.

Exercise 2 (interpretation). Only (c) is correct.
(a) "95% probability mu is in [12.1, 15.3]" is wrong: mu is fixed; the interval
    either contains it or not. That is a credible-interval statement.
(b) "95% of the data lie in the interval" is wrong: the interval is for the mean,
    and it shrinks as n grows while the data's spread does not.
(c) "If we repeated the study many times, about 95% of the intervals computed this
    way would contain mu" is the coverage statement.
(d) "A 99% interval would be narrower" is wrong: higher confidence needs a wider interval.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats

from confidence_intervals import z_critical


def sample_size_for_width(sigma: float, width: float, confidence: float = 0.95) -> int:
    """Smallest n whose z-interval x_bar +- z sigma / sqrt(n) has total width <= width."""
    z = z_critical(confidence)
    return math.ceil((2 * z * sigma / width) ** 2 - 1e-9)


def welch_diff_interval(x, y, confidence: float = 0.95) -> tuple[float, float]:
    """Interval for mean(x) - mean(y) without assuming equal variances (Welch-Satterthwaite df)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    vx, vy = x.var(ddof=1) / x.size, y.var(ddof=1) / y.size
    se = math.sqrt(vx + vy)
    df = (vx + vy) ** 2 / (vx ** 2 / (x.size - 1) + vy ** 2 / (y.size - 1))
    half = stats.t.ppf(0.5 + confidence / 2, df) * se
    d = x.mean() - y.mean()
    return float(d - half), float(d + half)


def exact_coverage(interval, n: int, p: float) -> float:
    """Exact coverage of a proportion interval: sum of Binomial(n, p) probabilities
    of the k values whose interval(k, n) contains p."""
    ks = np.arange(n + 1)
    pmf = stats.binom.pmf(ks, n, p)
    covered = np.array([interval(int(k), n)[0] <= p <= interval(int(k), n)[1] for k in ks])
    return float(pmf[covered].sum())


def prediction_interval(x, confidence: float = 0.95) -> tuple[float, float]:
    """Interval for one new observation from the same normal population:
    x_bar +- t * s * sqrt(1 + 1/n)."""
    x = np.asarray(x, dtype=float)
    n = x.size
    half = stats.t.ppf(0.5 + confidence / 2, n - 1) * x.std(ddof=1) * math.sqrt(1 + 1 / n)
    return float(x.mean() - half), float(x.mean() + half)
