"""Confidence intervals from chapter 3.10, written out from their formulas."""
from __future__ import annotations

from statistics import NormalDist

import numpy as np
from scipy import stats


def z_critical(confidence: float) -> float:
    """The value z with P(-z <= Z <= z) = confidence for Z ~ N(0, 1)."""
    return NormalDist().inv_cdf(0.5 + confidence / 2)


def z_interval(x, sigma: float, confidence: float = 0.95) -> tuple[float, float]:
    """Interval for a mean when the population standard deviation sigma is known."""
    x = np.asarray(x, dtype=float)
    half = z_critical(confidence) * sigma / np.sqrt(x.size)
    return float(x.mean() - half), float(x.mean() + half)


def t_interval(x, confidence: float = 0.95) -> tuple[float, float]:
    """Student t interval for a mean with unknown standard deviation (n - 1 degrees of freedom)."""
    x = np.asarray(x, dtype=float)
    n = x.size
    if n < 2:
        raise ValueError("need at least two observations")
    se = x.std(ddof=1) / np.sqrt(n)
    half = stats.t.ppf(0.5 + confidence / 2, df=n - 1) * se
    return float(x.mean() - half), float(x.mean() + half)


def wald_interval(k: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Textbook normal-approximation interval for a proportion: p_hat +- z * sqrt(p_hat (1 - p_hat) / n)."""
    p = k / n
    half = z_critical(confidence) * np.sqrt(p * (1 - p) / n)
    return float(p - half), float(p + half)


def wilson_interval(k: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a proportion (Wilson 1927)."""
    z = z_critical(confidence)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return float(centre - half), float(centre + half)


def bootstrap_percentile_interval(x, statistic=np.mean, confidence: float = 0.95,
                                  n_boot: int = 10_000, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap interval: the middle `confidence` share of resampled statistics."""
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    boot = statistic(x[idx], axis=1)
    alpha = 1 - confidence
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def coverage(make_interval, sample, truth: float, n_rep: int = 10_000, seed: int = 0) -> float:
    """Fraction of repeated experiments whose interval contains the true value.

    `sample(rng)` draws one dataset; `make_interval(data)` returns (lo, hi).
    """
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_rep):
        lo, hi = make_interval(sample(rng))
        hits += lo <= truth <= hi
    return hits / n_rep
