"""Tools for checking the statistics behind a claimed improvement.

Everything here works from numbers a paper reports (a count of correct
predictions out of n) or from per-example outcomes you recomputed yourself.
"""
from __future__ import annotations

import re
from math import sqrt

import numpy as np
from scipy.stats import binom


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion k/n (z=1.96 gives about 95%)."""
    if n <= 0 or not 0 <= k <= n:
        raise ValueError("need n > 0 and 0 <= k <= n")
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value.

    b = examples model A got right and model B got wrong; c = the reverse.
    Under the null hypothesis each disagreement is equally likely to favour
    either model, so, conditional on b + c, b is Binomial(b + c, 1/2); the
    p-value is min(1, 2 P(X <= min(b, c))) for X ~ Binomial(b + c, 1/2).
    """
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * float(binom.cdf(min(b, c), n, 0.5)))


def paired_bootstrap_diff(correct_a: np.ndarray, correct_b: np.ndarray,
                          n_boot: int = 2000, seed: int = 0,
                          level: float = 0.95) -> tuple[float, float, float]:
    """Bootstrap CI for accuracy(A) - accuracy(B) on the same test examples.

    Whole examples are resampled, so the pairing between A and B is kept.
    Returns (observed difference, lower, upper).
    """
    a = np.asarray(correct_a, dtype=float)
    b = np.asarray(correct_b, dtype=float)
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        raise ValueError("need two equal-length, non-empty 1-D arrays")
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    boots = d[idx].mean(axis=1)
    alpha = (1 - level) / 2
    lo, hi = np.quantile(boots, [alpha, 1 - alpha])
    return float(d.mean()), float(lo), float(hi)


def mean_ci_t(values: np.ndarray, level: float = 0.95) -> tuple[float, float, float]:
    """Mean and t-based confidence interval, e.g. over runs with different seeds."""
    from scipy.stats import t

    v = np.asarray(values, dtype=float)
    if v.size < 2:
        raise ValueError("need at least two runs")
    m = float(v.mean())
    half = float(t.ppf(0.5 + level / 2, v.size - 1) * v.std(ddof=1) / sqrt(v.size))
    return m, m - half, m + half


def required_test_size(p: float, half_width: float, z: float = 1.96) -> int:
    """Test-set size so a normal-approximation CI for accuracy p has the given half-width."""
    if not 0 < p < 1 or half_width <= 0:
        raise ValueError("need 0 < p < 1 and half_width > 0")
    return int(np.ceil(z**2 * p * (1 - p) / half_width**2))


_HEADING = re.compile(r"^\s*(\d+(?:\.\d+)*)\.?\s+([A-Z][^\n]{2,80})$")


def outline(text: str) -> list[tuple[str, str]]:
    """Extract numbered section headings, e.g. ('3.2', 'Training details'), from paper text.

    A first-pass aid: it reads only lines that start with a section number
    followed by a capitalised title, and skips lines that end like sentences.
    """
    found = []
    for line in text.splitlines():
        m = _HEADING.match(line)
        if m and not m.group(2).rstrip().endswith((".", ",", ";")):
            found.append((m.group(1), m.group(2).strip()))
    return found


def outcomes_from_counts(both: int, a_only: int, b_only: int, neither: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-example correctness arrays (A, B) with the given agreement pattern."""
    a = np.repeat([1, 1, 0, 0], [both, a_only, b_only, neither]).astype(bool)
    b = np.repeat([1, 0, 1, 0], [both, a_only, b_only, neither]).astype(bool)
    return a, b


def best_of_k_inflation(k: int, mean: float = 90.0, sd: float = 0.5,
                        repeats: int = 5000, seed: int = 0) -> float:
    """Average gain from reporting the best of k seeds instead of a typical seed."""
    rng = np.random.default_rng(seed)
    runs = rng.normal(mean, sd, size=(repeats, k))
    return float(runs.max(axis=1).mean() - mean)
