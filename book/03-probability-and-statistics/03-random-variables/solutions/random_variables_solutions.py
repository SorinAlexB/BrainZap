"""Reference solutions for the chapter 3.3 exercises.

Exercise 1 (why the CDF is quicker). M <= m exactly when both dice are <= m,
which has probability (m/6)^2 because the dice are independent. Then
P(M = m) = (m/6)^2 - ((m-1)/6)^2 = (2m - 1)/36.

Exercise 4 (proof). K <= k  <=>  ln(1-U)/ln(1-p) <= k  <=>  ln(1-U) >= k ln(1-p)
(dividing by the negative ln(1-p) flips the inequality)  <=>  1 - U >= (1-p)^k
<=>  U <= 1 - (1-p)^k, which has probability 1 - (1-p)^k = F(k).
The ceiling is what makes K an integer: K <= k for integer k iff the real value is <= k.

Exercise 5 (derivation). For y >= 0, F_Y(y) = P(-sqrt(y) <= Z <= sqrt(y))
= Phi(sqrt(y)) - Phi(-sqrt(y)) = 2 Phi(sqrt(y)) - 1, by the symmetry of Z.
Differentiate with the chain rule: f_Y(y) = 2 phi(sqrt(y)) * 1/(2 sqrt(y)) = phi(sqrt(y))/sqrt(y).

Exercise 6 (why above 0.95). DKW bounds P(D_n > eps) by 2 exp(-2 n eps^2) = alpha.
It is an inequality valid for every n and every continuous F, so it can only be
conservative. For n = 200 the exact probability, scipy.stats.kstwo.sf(eps, 200),
is about 0.047, so the expected coverage is about 0.953. (As n grows the bound
becomes nearly tight: the limiting Kolmogorov tail is 2 exp(-2t^2) - 2 exp(-8t^2) + ...)
"""
from __future__ import annotations

import itertools
import math
from fractions import Fraction

import numpy as np
from scipy import stats

from random_variables import dkw_epsilon, ks_distance, pmf_of


def max_of_two_dice() -> dict:
    """Exercise 1: PMF of the larger of two dice by enumeration."""
    space = list(itertools.product(range(1, 7), repeat=2))
    return pmf_of(space, max)


def max_formula(m: int) -> Fraction:
    """Exercise 1: (2m - 1)/36."""
    return Fraction(2 * m - 1, 36)


def exponential_quantile(u: float, rate: float) -> float:
    """Exercise 2: F^{-1}(u) = -ln(1 - u)/rate."""
    return -math.log1p(-u) / rate


def sample_pareto(alpha: float, n: int, seed: int = 0) -> np.ndarray:
    """Exercise 3: F^{-1}(u) = (1 - u)^(-1/alpha), Pareto with minimum 1."""
    u = np.random.default_rng(seed).random(n)
    return (1 - u) ** (-1 / alpha)


def sample_geometric(p: float, n: int, seed: int = 0) -> np.ndarray:
    """Exercise 4: number of tries until the first success, by inversion."""
    u = np.random.default_rng(seed).random(n)
    k = np.ceil(np.log1p(-u) / np.log1p(-p)).astype(np.int64)
    return np.maximum(k, 1)          # u = 0 exactly would give 0; it has probability 0 but guard anyway


def chi2_1_cdf(y: np.ndarray) -> np.ndarray:
    """Exercise 5: CDF of Z^2, 2 Phi(sqrt(y)) - 1 for y >= 0."""
    y = np.asarray(y, dtype=float)
    return np.where(y < 0, 0.0, 2 * stats.norm.cdf(np.sqrt(np.clip(y, 0, None))) - 1)


def chi2_1_pdf(y: np.ndarray) -> np.ndarray:
    """Exercise 5: density of Z^2, phi(sqrt(y))/sqrt(y) for y > 0."""
    y = np.asarray(y, dtype=float)
    return stats.norm.pdf(np.sqrt(y)) / np.sqrt(y)


def dkw_coverage(n: int = 200, n_samples: int = 2_000, alpha: float = 0.05, seed: int = 0) -> float:
    """Exercise 6: fraction of Uniform(0,1) samples whose D_n is inside the DKW band."""
    rng = np.random.default_rng(seed)
    eps = dkw_epsilon(n, alpha)
    covered = 0
    for _ in range(n_samples):
        covered += ks_distance(rng.random(n), lambda t: t) <= eps
    return covered / n_samples
