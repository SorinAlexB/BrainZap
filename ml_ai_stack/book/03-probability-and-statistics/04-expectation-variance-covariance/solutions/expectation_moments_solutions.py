"""Reference solutions for the chapter 3.4 exercises.

Exercise 1 (why linearity is allowed). E[sum of I_pair] = sum of E[I_pair] holds for
any random variables, dependent or not; each E[I_pair] = P(pair matches) = 1/365.

Exercise 3 (proof). F = sum_i I_i with I_i = 1 if card i is in place, P(I_i = 1) = 1/n,
so E[F] = n * 1/n = 1. E[F^2] = sum_i E[I_i] + sum_{i != j} E[I_i I_j]
= 1 + n(n-1) * 1/(n(n-1)) = 2, so Var[F] = 2 - 1 = 1 (for n >= 2).

Exercise 4 (proof). Cov[aX + b, cY + d] = ac Cov[X, Y] (constants drop out after
centring) and sd[aX + b] = |a| sd[X], so the correlation is ac/(|a||c|) Corr = sign(ac) Corr.

Exercise 6 (proof). The centred rows sum to the zero vector, so at most n - 1 of them
are linearly independent; S = Xc^T Xc / (n-1) has rank = rank(Xc) <= n - 1. If n <= d, S is
singular and Sigma^{-1} (Mahalanobis distance, Gaussian density) does not exist; you need
more data, fewer features, or a regularised estimate such as S + lambda I.
"""
from __future__ import annotations

import itertools
import math
from fractions import Fraction

import numpy as np

from expectation_moments import covariance_matrix, expectation, variance


def expected_matching_pairs(k: int, days: int = 365) -> float:
    """Exercise 1: E[number of pairs sharing a birthday] = C(k, 2) / days."""
    return math.comb(k, 2) / days


def simulate_matching_pairs(k: int, n_trials: int, days: int = 365, seed: int = 0) -> float:
    """Exercise 1: average number of matching pairs over simulated rooms."""
    rng = np.random.default_rng(seed)
    b = rng.integers(0, days, size=(n_trials, k))
    total = 0
    for i, j in itertools.combinations(range(k), 2):
        total += int((b[:, i] == b[:, j]).sum())
    return total / n_trials


def total_of_dice_pmf(n: int) -> dict:
    """Exercise 2: exact PMF of the total of n fair dice."""
    pmf = {0: Fraction(1)}
    for _ in range(n):
        new: dict = {}
        for s, p in pmf.items():
            for face in range(1, 7):
                new[s + face] = new.get(s + face, 0) + p * Fraction(1, 6)
        pmf = new
    return pmf


def var_total_and_mean(n: int) -> tuple[Fraction, Fraction]:
    """Exercise 2: Var of the total (35n/12) and of the average (35/(12n))."""
    return Fraction(35, 12) * n, Fraction(35, 12) / n


def simulate_fixed_points(n: int, n_trials: int, seed: int = 0) -> tuple[float, float]:
    """Exercise 3: sample mean and variance of the number of fixed points."""
    rng = np.random.default_rng(seed)
    perms = np.argsort(rng.random((n_trials, n)), axis=1)    # uniform random permutations
    f = (perms == np.arange(n)).sum(axis=1)
    return float(f.mean()), float(f.var(ddof=1))


def correlation_after_units(x: np.ndarray, y: np.ndarray, a: float, b: float,
                            c: float, d: float) -> float:
    """Exercise 4: Corr[aX + b, cY + d] from data."""
    return float(np.corrcoef(a * x + b, c * y + d)[0, 1])


def summarize(x: np.ndarray) -> tuple[int, float, float]:
    """Exercise 5: (n, mean, M2) of a shard."""
    x = np.asarray(x, dtype=float)
    m = x.mean()
    return x.size, float(m), float(((x - m) ** 2).sum())


def merge(a: tuple[int, float, float], b: tuple[int, float, float]) -> tuple[int, float, float]:
    """Exercise 5: combine two (n, mean, M2) summaries.

    With delta = mean_b - mean_a and n = n_a + n_b:
      mean = mean_a + delta * n_b / n
      M2   = M2_a + M2_b + delta^2 * n_a * n_b / n
    The last term is the spread between the two shard means.
    """
    na, ma, m2a = a
    nb, mb, m2b = b
    n = na + nb
    if n == 0:
        return 0, 0.0, 0.0
    delta = mb - ma
    return n, ma + delta * nb / n, m2a + m2b + delta * delta * na * nb / n


def covariance_rank(n: int, d: int, seed: int = 0) -> int:
    """Exercise 6: rank of the sample covariance of n random points in d dimensions."""
    X = np.random.default_rng(seed).normal(size=(n, d))
    return int(np.linalg.matrix_rank(covariance_matrix(X)))
