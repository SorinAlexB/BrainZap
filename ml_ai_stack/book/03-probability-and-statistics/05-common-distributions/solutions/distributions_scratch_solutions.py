"""Reference solutions for the chapter 3.5 exercises.

Exercise 4 (proof). P(K > n) = (1 - p)^n: the first n trials all fail. Then
P(K > m + n | K > m) = (1 - p)^(m+n) / (1 - p)^m = (1 - p)^n = P(K > n).

Exercise 5 (derivation). Given lambda, X is Poisson, so E[X | lambda] = Var[X | lambda] = lambda.
E[X] = E[lambda] and Var[X] = E[lambda] + Var[lambda] = r/beta + r/beta^2 > E[X].
With r = 2, beta = 0.5: E[X] = 4, Var[X] = 4 + 8 = 12.

Exercise 6 (shape). Beta(0.5, 0.5) is U-shaped: its density x^(-1/2) (1-x)^(-1/2) / pi
is infinite at both ends and smallest at x = 1/2 (it is the arcsine distribution).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats

from distributions_scratch import binomial_cdf, binomial_pmf, normal_cdf, poisson_cdf, poisson_pmf


def typo_probs(n: int = 2000, p: float = 0.001) -> dict[str, float]:
    """Exercise 1: P(0) and P(>= 3) under the binomial and the Poisson approximation."""
    lam = n * p
    return {
        "binom_0": binomial_pmf(0, n, p),
        "poisson_0": poisson_pmf(0, lam),
        "binom_ge3": 1 - binomial_cdf(2, n, p),
        "poisson_ge3": 1 - poisson_cdf(2, lam),
    }


def height_probs(mu: float = 170, sigma: float = 10) -> tuple[float, float, tuple[float, float]]:
    """Exercise 2: P(H > 190), P(160 < H < 180), and the central 95% interval."""
    p_tall = 1 - normal_cdf(190, mu, sigma)
    p_mid = normal_cdf(180, mu, sigma) - normal_cdf(160, mu, sigma)
    lo, hi = stats.norm(mu, sigma).ppf([0.025, 0.975])
    return p_tall, p_mid, (float(lo), float(hi))


def sum_of_exponentials(k: int, rate: float, size: int, seed: int = 0) -> np.ndarray:
    """Exercise 3: samples of the sum of k independent Exponential(rate) variables."""
    rng = np.random.default_rng(seed)
    return rng.exponential(scale=1 / rate, size=(size, k)).sum(axis=1)


def geometric_tail(n: int, p: float) -> float:
    """Exercise 4: P(K > n) = (1 - p)^n."""
    return (1 - p) ** n


def gamma_poisson_counts(r: float, beta: float, size: int, seed: int = 0) -> np.ndarray:
    """Exercise 5: counts X with lambda ~ Gamma(r, rate beta), X | lambda ~ Poisson(lambda)."""
    rng = np.random.default_rng(seed)
    lam = rng.gamma(shape=r, scale=1 / beta, size=size)
    return rng.poisson(lam)


def beta_from_gammas(a: float, b: float, size: int, seed: int = 0) -> np.ndarray:
    """Exercise 6: X / (X + Y) with X ~ Gamma(a, 1), Y ~ Gamma(b, 1)."""
    rng = np.random.default_rng(seed)
    x = rng.gamma(a, 1.0, size)
    y = rng.gamma(b, 1.0, size)
    return x / (x + y)
