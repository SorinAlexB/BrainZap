"""Reference solutions for the chapter 2.5 exercises.

Exercise 1. (a) Yes: it is the null space of the 1x3 matrix [1 1 1].
(b) No: (1, 0) and (0, -1) are in it but their sum (1, -1) has xy = -1 < 0.
(c) No: it does not contain (0, 0); also 2 * (0, 1) = (0, 2) is not on the line.
(d) Yes: the zero polynomial has p(1) = 0, and (a p + b q)(1) = a p(1) + b q(1) = 0.

Exercise 2. R2 - 4 R1 = [0, -3, -6], R3 - 7 R1 = [0, -6, -12], R3 - 2 R2 = 0.
RREF: [[1, 0, -1], [0, 1, 2], [0, 0, 0]]. Rank 2. Column-space basis:
(1, 4, 7) and (2, 5, 8). Null space: x3 free, x1 = x3, x2 = -2 x3: basis (1, -2, 1).
2 + 1 = 3.

Exercise 4. C(AB) is contained in C(A), so rank AB <= rank A. If Bx = 0 then ABx = 0,
so N(B) is contained in N(AB), so nullity(AB) >= nullity(B); both have the same
number of columns, so by rank-nullity rank AB <= rank B. A linear network
x -> W2 (W1 x) with W1 of shape 3 x n has rank(W2 W1) <= rank(W1) <= 3.

Exercise 5. t^j = sum_k C(j, k) s^(j-k) (t - s)^k, so d_k = sum_{j>=k} a_j C(j, k) s^(j-k).
Differentiating p(t) = sum_k d_k (t - s)^k k times and setting t = s leaves
k! d_k, so d_k = p^(k)(s) / k!: the Taylor coefficients of p at s.
"""
from __future__ import annotations

from math import comb
from typing import Sequence

import numpy as np

from vecspace_scratch import null_space, rref


def subspace_answers() -> dict[str, bool]:
    """Exercise 1: which sets are subspaces."""
    return {"a": True, "b": False, "c": False, "d": True}


def general_solution(A: Sequence[Sequence[float]], b: Sequence[float],
                     tol: float = 1e-10) -> tuple[list[float], list[list[float]]] | None:
    """(particular solution, null-space basis) of A x = b, or None if inconsistent."""
    n = len(A[0])
    aug = [list(row) + [bi] for row, bi in zip(A, b)]
    R, pivots = rref(aug, tol)
    if n in pivots:                      # a row reads 0 = nonzero
        return None
    x_p = [0.0] * n
    for row, pc in enumerate(pivots):
        x_p[pc] = R[row][n]
    return x_p, null_space(A, tol)


def rank_product_experiment(seed: int = 0, r1: int = 4, ra: int = 3, rb: int = 2) -> tuple[int, int, int]:
    """Ranks of A (6 x r1, rank ra), B (r1 x 8, rank rb) and AB."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(6, ra)) @ rng.normal(size=(ra, r1))
    B = rng.normal(size=(r1, rb)) @ rng.normal(size=(rb, 8))
    rk = np.linalg.matrix_rank
    return int(rk(A)), int(rk(B)), int(rk(A @ B))


def to_shifted_basis(coeffs: Sequence[float], s: float) -> list[float]:
    """Coefficients d with sum_j a_j t^j = sum_k d_k (t - s)^k."""
    d = len(coeffs) - 1
    return [sum(coeffs[j] * comb(j, k) * s ** (j - k) for j in range(k, d + 1)) for k in range(d + 1)]
