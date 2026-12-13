"""Reference solutions for the chapter 5.6 exercises.

Exercise 1. (1.960 + 1.282)^2 = 10.51. sigma^2 = 0.2 * 0.8 + 0.22 * 0.78 = 0.3316.
delta^2 = 0.02^2 = 0.0004. n = 10.51 * 0.3316 / 0.0004 = 8,713 per group with the rounded
z values; with unrounded z values the exact result is 8,710.65, so the function returns 8,711.

Exercise 2. n = 16 * 50^2 / 2^2 = 16 * 2500 / 4 = 10,000 per group. The 16 is
(z_0.975 + z_0.8)^2 * 2 = (1.960 + 0.842)^2 * 2 = 7.85 * 2 = 15.7, rounded up:
the factor 2 is because both groups contribute variance s^2 to the difference.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

from ab_testing import power_two_proportions


def lehr_n(sd: float, delta: float) -> float:
    """Lehr's rule of thumb for alpha = 0.05 two-sided and 80% power: 16 sd^2 / delta^2 per group."""
    return 16 * sd ** 2 / delta ** 2


def minimum_detectable_lift(p1: float, n: int, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest delta > 0 detectable with the given power at n users per group (bisection)."""
    lo, hi = 1e-9, 1 - p1 - 1e-9
    if power_two_proportions(p1, p1 + hi, n, alpha) < power:
        raise ValueError("no lift is detectable with this n")
    for _ in range(100):
        mid = (lo + hi) / 2
        if power_two_proportions(p1, p1 + mid, n, alpha) >= power:
            hi = mid
        else:
            lo = mid
    return hi


def holm(pvalues, alpha: float = 0.05) -> np.ndarray:
    """Holm step-down: boolean array, True where the hypothesis is rejected."""
    p = np.asarray(pvalues, dtype=float)
    m = p.size
    reject = np.zeros(m, dtype=bool)
    for k, i in enumerate(np.argsort(p)):                    # k = 0, 1, ...: threshold alpha / (m - k)
        if p[i] <= alpha / (m - k):
            reject[i] = True
        else:
            break
    return reject


def peeking_false_positive_rate(nominal_alpha: float, looks: int, n_sims: int = 200_000, seed: int = 0) -> float:
    """Probability that |Z_k| exceeds the nominal two-sided threshold at any of `looks` equally spaced looks, under H0."""
    rng = np.random.default_rng(seed)
    s = rng.standard_normal((n_sims, looks)).cumsum(axis=1)
    z = s / np.sqrt(np.arange(1, looks + 1))
    return float((np.abs(z) > norm.ppf(1 - nominal_alpha / 2)).any(axis=1).mean())


def pocock_nominal_alpha(looks: int, overall: float = 0.05, n_sims: int = 200_000, seed: int = 0) -> float:
    """Constant per-look level whose overall false positive rate is `overall` (bisection on simulation)."""
    lo, hi = overall / looks, overall
    for _ in range(30):
        mid = (lo + hi) / 2
        if peeking_false_positive_rate(mid, looks, n_sims, seed) > overall:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2
