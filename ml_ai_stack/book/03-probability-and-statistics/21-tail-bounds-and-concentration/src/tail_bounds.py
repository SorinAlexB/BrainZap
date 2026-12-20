"""Tail bounds and concentration inequalities, each checked against simulation.

Markov, Chebyshev, Chernoff, Hoeffding, Bernstein, the union bound, Jensen's inequality,
and the sample sizes they imply for evaluating a model.
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
from scipy import stats


def markov_bound(mean: float, a: float) -> float:
    """P(X >= a) <= E[X] / a for X >= 0."""
    if a <= 0:
        raise ValueError("a must be positive")
    return min(1.0, mean / a)


def chebyshev_bound(var: float, c: float) -> float:
    """P(|X - mu| >= c) <= Var(X) / c**2."""
    if c <= 0:
        raise ValueError("c must be positive")
    return min(1.0, var / c**2)


def chernoff_bound(log_mgf: Callable[[float], float], a: float, t_max: float = 20.0, grid: int = 4000) -> tuple[float, float]:
    """min over t > 0 of exp(-t a + log M(t)); returns (bound, best t)."""
    ts = np.linspace(1e-4, t_max, grid)
    vals = np.array([log_mgf(t) - t * a for t in ts])
    i = int(np.argmin(vals))
    return float(min(1.0, math.exp(vals[i]))), float(ts[i])


def binomial_log_mgf(n: int, p: float) -> Callable[[float], float]:
    return lambda t: n * math.log(1 - p + p * math.exp(t))


def hoeffding_bound(n: int, eps: float, low: float = 0.0, high: float = 1.0, two_sided: bool = True) -> float:
    """P(|mean - mu| >= eps) <= 2 exp(-2 n eps^2 / (b - a)^2) for i.i.d. values in [a, b]."""
    b = math.exp(-2 * n * eps**2 / (high - low) ** 2)
    return min(1.0, (2 if two_sided else 1) * b)


def bernstein_bound(n: int, eps: float, var: float, bound: float, two_sided: bool = True) -> float:
    """P(|mean - mu| >= eps) <= 2 exp(-n eps^2 / (2 var + 2 bound eps / 3)) when |X - mu| <= bound."""
    b = math.exp(-n * eps**2 / (2 * var + 2 * bound * eps / 3))
    return min(1.0, (2 if two_sided else 1) * b)


def deviation_rate(p: float, n: int, eps: float, trials: int, seed: int = 0) -> float:
    """Simulated P(|mean of n Bernoulli(p) - p| >= eps)."""
    rng = np.random.default_rng(seed)
    means = rng.binomial(n, p, size=trials) / n
    return float(np.mean(np.abs(means - p) >= eps - 1e-12))


def best_of_k_gap(k: int, n: int, p: float = 0.7, trials: int = 2000, seed: int = 0) -> tuple[float, float]:
    """k models all with true accuracy p, scored on the same n test examples (independent errors).
    Returns (mean optimism of the best test score, fraction of trials where some model is off by >= eps_k),
    where eps_k is the Hoeffding-plus-union radius at delta = 0.05."""
    rng = np.random.default_rng(seed)
    scores = rng.binomial(n, p, size=(trials, k)) / n
    eps = hoeffding_radius(n, 0.05, k)
    optimism = float((scores.max(1) - p).mean())
    fail = float(np.mean(np.abs(scores - p).max(1) >= eps))
    return optimism, fail


def hoeffding_radius(n: int, delta: float, k: int = 1) -> float:
    """eps such that, with probability >= 1 - delta, all k means are within eps (union bound)."""
    return math.sqrt(math.log(2 * k / delta) / (2 * n))


def sample_size(eps: float, delta: float, method: str = "hoeffding", var: float = 0.25, k: int = 1) -> int:
    """Examples needed so a [0, 1] mean is within eps with probability 1 - delta (for each of k means)."""
    d = delta / k
    if method == "hoeffding":
        n = math.log(2 / d) / (2 * eps**2)
    elif method == "chebyshev":
        n = var / (d * eps**2)
    elif method == "normal":
        n = (stats.norm.ppf(1 - d / 2) ** 2) * var / eps**2
    else:
        raise ValueError(method)
    return int(math.ceil(n))


def jensen_gap(f: Callable[[np.ndarray], np.ndarray], x: np.ndarray) -> float:
    """E[f(X)] - f(E[X]); non-negative for convex f."""
    return float(np.mean(f(x)) - f(np.array(np.mean(x))))
