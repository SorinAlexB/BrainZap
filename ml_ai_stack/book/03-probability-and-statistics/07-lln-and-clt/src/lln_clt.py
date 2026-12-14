"""Chapter 3.7: tail inequalities, the law of large numbers and the central limit theorem."""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

BERRY_ESSEEN_C = 0.4748   # best known upper bound on the constant (Shevtsova 2011)


def normal_cdf(x):
    """Standard normal CDF via the error function (works on arrays)."""
    x = np.asarray(x, dtype=float)
    return 0.5 * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))


def markov_bound(mean: float, a: float) -> float:
    """Markov: P(X >= a) <= E[X] / a for X >= 0 and a > 0."""
    if a <= 0:
        raise ValueError("a must be positive")
    return min(1.0, mean / a)


def chebyshev_bound(k: float) -> float:
    """Chebyshev: P(|X - mu| >= k sigma) <= 1 / k^2."""
    if k <= 0:
        raise ValueError("k must be positive")
    return min(1.0, 1.0 / k ** 2)


def lln_bound(variance: float, n: int, eps: float) -> float:
    """Weak LLN via Chebyshev: P(|mean_n - mu| >= eps) <= variance / (n eps^2)."""
    return min(1.0, variance / (n * eps ** 2))


def running_mean(x: np.ndarray) -> np.ndarray:
    """Means of the first 1, 2, ..., n values."""
    x = np.asarray(x, dtype=float)
    return np.cumsum(x) / np.arange(1, x.size + 1)


def standardized_means(sampler: Callable[[np.random.Generator, tuple], np.ndarray],
                       n: int, reps: int, mu: float, sigma: float, seed: int = 0) -> np.ndarray:
    """reps values of sqrt(n) (mean of n draws - mu) / sigma.

    `sampler(rng, shape)` returns an array of independent draws with the given shape.
    """
    rng = np.random.default_rng(seed)
    x = sampler(rng, (reps, n))
    return math.sqrt(n) * (x.mean(axis=1) - mu) / sigma


def ks_to_normal(z: np.ndarray) -> float:
    """sup |F_n - Phi| for a sample z (Kolmogorov-Smirnov distance to N(0, 1))."""
    z = np.sort(np.asarray(z, dtype=float))
    n = z.size
    f = normal_cdf(z)
    i = np.arange(1, n + 1)
    return float(max(np.max(i / n - f), np.max(f - (i - 1) / n)))


def berry_esseen_bound(third_abs_moment: float, sigma: float, n: int,
                       c: float = BERRY_ESSEEN_C) -> float:
    """Upper bound on sup |P(Z_n <= x) - Phi(x)|: c rho / (sigma^3 sqrt(n)), rho = E|X - mu|^3."""
    return c * third_abs_moment / (sigma ** 3 * math.sqrt(n))


def binomial_normal_approx(k: int, n: int, p: float, continuity: bool = True) -> float:
    """Normal approximation to P(Binomial(n, p) <= k), optionally with continuity correction."""
    mu, sd = n * p, math.sqrt(n * p * (1 - p))
    x = k + 0.5 if continuity else k
    return float(normal_cdf((x - mu) / sd))


def monte_carlo_interval(values: np.ndarray, z: float = 1.96) -> tuple[float, float, float]:
    """(mean, lower, upper) of the CLT interval mean +/- z * sd / sqrt(n)."""
    values = np.asarray(values, dtype=float)
    m = values.mean()
    half = z * values.std(ddof=1) / math.sqrt(values.size)
    return float(m), float(m - half), float(m + half)
