"""Reference solutions for the chapter 3.21 exercises."""
from __future__ import annotations

import math

import numpy as np


def cantelli_bound(var: float, c: float) -> float:
    """One-sided Chebyshev: P(X - mu >= c) <= var / (var + c^2)."""
    return var / (var + c**2)


def chernoff_poisson(lam: float, a: float) -> float:
    """Optimal Chernoff bound for Poisson(lam), a > lam: exp(-lam) (e lam / a)^a."""
    if a <= lam:
        return 1.0
    return math.exp(-lam + a - a * math.log(a / lam))


def dkw_radius(n: int, delta: float) -> float:
    """Dvoretzky-Kiefer-Wolfowitz: sup |F_n - F| <= eps with probability >= 1 - delta."""
    return math.sqrt(math.log(2 / delta) / (2 * n))


def sup_cdf_deviation(n: int, trials: int, seed: int = 0) -> np.ndarray:
    """sup_x |F_n(x) - x| for n uniforms, over many trials."""
    rng = np.random.default_rng(seed)
    u = np.sort(rng.random((trials, n)), axis=1)
    i = np.arange(1, n + 1)
    return np.maximum(np.abs(i / n - u).max(1), np.abs(u - (i - 1) / n).max(1))


def median_of_means(x: np.ndarray, groups: int, seed: int = 0) -> float:
    """Split into groups, average each, return the median of the averages."""
    rng = np.random.default_rng(seed)
    parts = np.array_split(rng.permutation(x), groups)
    return float(np.median([p.mean() for p in parts]))


def ucb_bonus(n_pulls: int, t: int) -> float:
    """UCB1's bonus sqrt(2 ln t / n): Hoeffding with delta = t^-4, one-sided."""
    return math.sqrt(2 * math.log(t) / n_pulls)
