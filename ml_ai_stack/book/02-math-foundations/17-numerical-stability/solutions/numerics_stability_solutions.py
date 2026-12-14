"""Reference solutions for the chapter 2.17 exercises.

Exercise 1. cos(1e-8) = 1 - 5e-17 + ..., which rounds to exactly 1.0 in float64
  (the gap below 1 is about 1.1e-16), so 1 - cos x gives 0. 2 sin^2(x/2) never subtracts
  and gives 5e-17, matching x^2 / 2.

Exercise 2. b^2 - 4ac = 1e16 - 4, whose square root rounds to 1e8, so -b + sqrt(...)
  cancels to 0 (or a few ulps of 1e8) and the small root comes out as 0 or as about 7.45e-9
  instead of 1e-8. Computing q = -(b + sign(b) sqrt(disc))/2 adds numbers of the same sign
  (no cancellation); the product of the roots is c/a, so the small root is c/q.

Exercise 3. Each update subtracts the current mean before squaring, so the numbers combined
  are deviations of size about 1, not values of size 1e9.

Exercise 4. loss_r = logsumexp(z_r) - z_r[label_r], averaged over rows.

Exercise 5. det(10 I) = 10^400 overflows float64 (max about 1.8e308), so log(det) = inf.
  The Cholesky factor of 10 I is sqrt(10) I, so 2 sum log L_ii = 400 log 10 = 921.03.
"""
from __future__ import annotations

import math

import numpy as np


def one_minus_cos(x: float) -> float:
    return 2.0 * math.sin(x / 2.0) ** 2


def naive_quadratic_roots(a: float, b: float, c: float) -> tuple[float, float]:
    d = math.sqrt(b * b - 4 * a * c)
    return (-b - d) / (2 * a), (-b + d) / (2 * a)


def stable_quadratic_roots(a: float, b: float, c: float) -> tuple[float, float]:
    """Real roots of a x^2 + b x + c, larger in size first. Requires b^2 >= 4ac."""
    disc = b * b - 4 * a * c
    if disc < 0:
        raise ValueError("complex roots")
    q = -(b + math.copysign(math.sqrt(disc), b)) / 2
    if q == 0:                       # b = 0 and c = 0: both roots are 0
        return 0.0, 0.0
    return q / a, c / q


def welford_variance(xs) -> float:
    n, mean, m2 = 0, 0.0, 0.0
    for x in xs:
        n += 1
        delta = x - mean
        mean += delta / n
        m2 += delta * (x - mean)
    if n == 0:
        raise ValueError("need at least one value")
    return m2 / n


def cross_entropy_from_logits(Z, labels) -> float:
    Z = np.asarray(Z, dtype=float)
    m = Z.max(axis=1, keepdims=True)
    lse = (m + np.log(np.exp(Z - m).sum(axis=1, keepdims=True)))[:, 0]
    return float(np.mean(lse - Z[np.arange(len(labels)), labels]))


def logdet_cholesky(A) -> float:
    L = np.linalg.cholesky(np.asarray(A, dtype=float))
    return float(2.0 * np.sum(np.log(np.diag(L))))
