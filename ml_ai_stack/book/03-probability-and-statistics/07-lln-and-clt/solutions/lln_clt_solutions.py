"""Reference solutions for the chapter 3.7 exercises.

Exercise 2 (why Chebyshev is larger). Chebyshev must hold for every distribution with
the same variance, including ones with much heavier tails than the near-normal mean of dice.

Exercise 3 (why mean 0, variance 1). Each uniform has mean 1/2 and variance 1/12; twelve
independent ones sum to mean 6 and variance 1. The approximation fails in the tails: the sum
is bounded in [-6, 6] and is too light-tailed, so P(|Z| > 3) is too small (about 0.0022 versus
0.0027). The CLT controls the CDF error uniformly, not relative errors far in the tails.

Exercise 6 (derivation). |X - p|^3 is (1 - p)^3 with probability p and p^3 with probability 1 - p,
so rho = p(1 - p)^3 + (1 - p)p^3 = p(1 - p)((1 - p)^2 + p^2).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats

from lln_clt import BERRY_ESSEEN_C


def examples_needed(p: float = 0.9, se_target: float = 0.01, z: float | None = None) -> int:
    """Exercise 1: smallest n with sqrt(p(1-p)/n) <= se_target, or z * sqrt(p(1-p)/n) <= se_target."""
    factor = 1.0 if z is None else z
    return math.ceil(factor ** 2 * p * (1 - p) / se_target ** 2 - 1e-9)


def n_chebyshev(var: float, eps: float, delta: float) -> int:
    """Exercise 2(a): smallest n with var / (n eps^2) <= delta."""
    return math.ceil(var / (eps ** 2 * delta) - 1e-9)


def n_clt(var: float, eps: float, delta: float) -> int:
    """Exercise 2(b): smallest n with z_{1 - delta/2} sqrt(var / n) <= eps."""
    z = stats.norm.ppf(1 - delta / 2)
    return math.ceil(z ** 2 * var / eps ** 2 - 1e-9)


def dice_miss_rate(n: int, eps: float = 0.1, reps: int = 20_000, seed: int = 0) -> float:
    """Exercise 2: simulated P(|mean of n dice - 3.5| >= eps)."""
    rng = np.random.default_rng(seed)
    means = rng.integers(1, 7, size=(reps, n)).mean(axis=1)
    return float(np.mean(np.abs(means - 3.5) >= eps))


def twelve_uniforms(size: int, seed: int = 0) -> np.ndarray:
    """Exercise 3: U1 + ... + U12 - 6."""
    return np.random.default_rng(seed).random((size, 12)).sum(axis=1) - 6


def minibatch_gradients(batch_sizes=(8, 32, 128, 512), reps: int = 4_000, seed: int = 0):
    """Exercise 4: returns (full gradient, {B: (mean of batch gradients, B * variance)})."""
    rng = np.random.default_rng(seed)
    n = 10_000
    x = rng.normal(size=n)
    y = 3 * x + rng.normal(size=n)
    w = 1.0
    per_point = 2 * (w * x - y) * x
    full = per_point.mean()
    out = {}
    for b in batch_sizes:
        idx = rng.integers(0, n, size=(reps, b))
        g = per_point[idx].mean(axis=1)
        out[b] = (float(g.mean()), float(b * g.var(ddof=1)))
    return float(full), out, float(per_point.var())


def pareto_coverage(n: int, alpha: float = 1.5, reps: int = 4_000, seed: int = 0) -> tuple[float, float]:
    """Exercise 5: (average sample mean, coverage of mean +/- 1.96 s / sqrt(n)) for Pareto(alpha)."""
    rng = np.random.default_rng(seed)
    data = (1 - rng.random((reps, n))) ** (-1 / alpha)
    m, s = data.mean(axis=1), data.std(axis=1, ddof=1)
    true_mean = alpha / (alpha - 1)
    half = 1.96 * s / math.sqrt(n)
    return float(np.median(m)), float(np.mean((m - half <= true_mean) & (true_mean <= m + half)))


def bernoulli_rho(p: float) -> float:
    """Exercise 6: E|X - p|^3 for X ~ Bernoulli(p)."""
    return p * (1 - p) * (p ** 2 + (1 - p) ** 2)


def binomial_sup_error(n: int, p: float) -> float:
    """Exercise 6: exact sup_z |P(Z_n <= z) - Phi(z)| for the standardised binomial mean.

    P(Z_n <= z) jumps at z_k = (k - np)/sqrt(np(1-p)); compare Phi(z_k) with the CDF value
    just after the jump (F(k)) and just before it (F(k-1)).
    """
    k = np.arange(0, n + 1)
    z = (k - n * p) / math.sqrt(n * p * (1 - p))
    after = stats.binom.cdf(k, n, p)
    before = np.concatenate([[0.0], after[:-1]])
    phi = stats.norm.cdf(z)
    return float(max(np.max(np.abs(after - phi)), np.max(np.abs(before - phi))))


def berry_esseen_bernoulli(n: int, p: float) -> float:
    """Exercise 6: C rho / (sigma^3 sqrt(n))."""
    sigma = math.sqrt(p * (1 - p))
    return BERRY_ESSEEN_C * bernoulli_rho(p) / (sigma ** 3 * math.sqrt(n))
