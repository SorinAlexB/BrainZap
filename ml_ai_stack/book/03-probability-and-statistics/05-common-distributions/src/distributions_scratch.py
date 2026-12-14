"""Chapter 3.5: the common distributions from scratch (PMF/PDF, CDF, sampling)."""
from __future__ import annotations

import math

import numpy as np


# ---------- discrete ----------

def bernoulli_pmf(k: int, p: float) -> float:
    """P(X = k) for X ~ Bernoulli(p), k in {0, 1}."""
    return p if k == 1 else (1 - p) if k == 0 else 0.0


def binomial_pmf(k: int, n: int, p: float) -> float:
    """P(X = k) for X ~ Binomial(n, p): C(n, k) p^k (1-p)^(n-k)."""
    if k < 0 or k > n:
        return 0.0
    return math.comb(n, k) * p ** k * (1 - p) ** (n - k)


def binomial_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p)."""
    return sum(binomial_pmf(i, n, p) for i in range(0, min(k, n) + 1))


def geometric_pmf(k: int, p: float) -> float:
    """P(K = k), K = number of trials up to and including the first success (k >= 1)."""
    return (1 - p) ** (k - 1) * p if k >= 1 else 0.0


def poisson_pmf(k: int, lam: float) -> float:
    """P(X = k) for X ~ Poisson(lam), computed in log space to avoid overflow."""
    if k < 0:
        return 0.0
    return math.exp(k * math.log(lam) - lam - math.lgamma(k + 1))


def poisson_cdf(k: int, lam: float) -> float:
    """P(X <= k) for X ~ Poisson(lam)."""
    return sum(poisson_pmf(i, lam) for i in range(0, k + 1))


# ---------- continuous ----------

def uniform_pdf(x: float, a: float = 0.0, b: float = 1.0) -> float:
    """Density of Uniform(a, b)."""
    return 1 / (b - a) if a <= x <= b else 0.0


def exponential_pdf(x: float, rate: float) -> float:
    """Density rate * exp(-rate x) for x >= 0."""
    return rate * math.exp(-rate * x) if x >= 0 else 0.0


def exponential_cdf(x: float, rate: float) -> float:
    """1 - exp(-rate x) for x >= 0."""
    return 1 - math.exp(-rate * x) if x >= 0 else 0.0


def normal_pdf(x: float, mu: float = 0.0, sigma: float = 1.0) -> float:
    """Gaussian density exp(-(x-mu)^2 / (2 sigma^2)) / (sigma sqrt(2 pi))."""
    z = (x - mu) / sigma
    return math.exp(-0.5 * z * z) / (sigma * math.sqrt(2 * math.pi))


def normal_cdf(x: float, mu: float = 0.0, sigma: float = 1.0) -> float:
    """Phi((x - mu)/sigma) via the error function: (1 + erf(z / sqrt 2)) / 2."""
    return 0.5 * (1 + math.erf((x - mu) / (sigma * math.sqrt(2))))


def beta_pdf(x: float, a: float, b: float) -> float:
    """Beta(a, b) density x^(a-1) (1-x)^(b-1) / B(a, b) on (0, 1)."""
    if not 0 < x < 1:
        return 0.0
    log_b = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    return math.exp((a - 1) * math.log(x) + (b - 1) * math.log1p(-x) - log_b)


def gamma_pdf(x: float, shape: float, rate: float) -> float:
    """Gamma(shape k, rate) density rate^k x^(k-1) exp(-rate x) / Gamma(k) for x > 0."""
    if x <= 0:
        return 0.0
    return math.exp(shape * math.log(rate) + (shape - 1) * math.log(x) - rate * x - math.lgamma(shape))


# ---------- sampling ----------

def box_muller(n: int, seed: int = 0) -> np.ndarray:
    """n standard normal samples from uniforms by the Box-Muller transform.

    R = sqrt(-2 ln U1) is the radius (R^2 is exponential with mean 2),
    theta = 2 pi U2 the angle; R cos(theta) and R sin(theta) are independent N(0, 1).
    """
    rng = np.random.default_rng(seed)
    m = (n + 1) // 2
    u1 = 1.0 - rng.random(m)                    # in (0, 1], so log is finite
    u2 = rng.random(m)
    r = np.sqrt(-2.0 * np.log(u1))
    z = np.concatenate([r * np.cos(2 * np.pi * u2), r * np.sin(2 * np.pi * u2)])
    return z[:n]


def binomial_by_bernoullis(n_trials: int, p: float, size: int, seed: int = 0) -> np.ndarray:
    """Binomial(n_trials, p) samples as sums of Bernoulli(p) indicators."""
    rng = np.random.default_rng(seed)
    return (rng.random((size, n_trials)) < p).sum(axis=1)


def poisson_by_arrivals(lam: float, size: int, seed: int = 0) -> np.ndarray:
    """Poisson(lam) samples: count Exponential(lam) inter-arrival gaps that fit in [0, 1]."""
    rng = np.random.default_rng(seed)
    out = np.empty(size, dtype=np.int64)
    for i in range(size):
        t, k = 0.0, 0
        while True:
            t += -math.log(1.0 - rng.random()) / lam
            if t > 1.0:
                break
            k += 1
        out[i] = k
    return out


def total_variation(p: np.ndarray, q: np.ndarray) -> float:
    """Total variation distance between two PMFs on the same support: half the L1 distance."""
    return 0.5 * float(np.abs(np.asarray(p) - np.asarray(q)).sum())
