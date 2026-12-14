"""Reference solutions for the chapter 2.6 exercises.

Exercise 1. ||x||_1 = 1 + 2 + 2 = 5, ||x||_2 = sqrt(1 + 4 + 4) = 3, ||x||_inf = 2.
Let s_i = sign(x_i) (any of +-1 where x_i = 0). Then ||x||_1 = sum s_i x_i = s . x
<= ||s||_2 ||x||_2 = sqrt(n) ||x||_2. Equality holds when x is a multiple of s,
i.e. all |x_i| are equal.

Exercise 2. (a) c = a.b / a.a = (1 + 3)/2 = 2, p = (2, 0, 2), error (-1, 2, 1),
and (-1, 2, 1) . (1, 0, 1) = 0. (b) a1 . a2 = 0, so the projections onto the two
orthogonal lines add up to the projection onto the plane:
p = 2 a1 + (2 / 1) a2 = (2, 2, 2); error (-1, 0, 1) is orthogonal to a1 and a2.
With non-orthogonal a1, a2 the two shadows would overlap and adding them would
count some directions twice; that is what (A^T A)^-1 corrects for.

Exercise 3. P^2 = A (A^T A)^-1 (A^T A) (A^T A)^-1 A^T = A (A^T A)^-1 A^T = P.
P^T = A ((A^T A)^-1)^T A^T = P because A^T A is symmetric. (I - P)^2 = I - 2P + P^2
= I - P and it is symmetric. P (I - P) = P - P^2 = 0, so for any u, v:
(P u) . ((I - P) v) = u^T P (I - P) v = 0.

Exercise 5. cond(A^T A) = cond(A)^2 (up to rounding). The normal equations and
the naive Q^T b version both lose accuracy like cond(A)^2 * eps; treating b as an
extra column of modified Gram-Schmidt tracks the Householder library closely.
"""
from __future__ import annotations

import numpy as np

from projections_scratch import gram_schmidt, lstsq_qr


def hand_norms() -> tuple[float, float, float]:
    """(L1, L2, Linf) of (1, -2, 2)."""
    return (5.0, 3.0, 2.0)


def hand_projections() -> tuple[list[float], list[float]]:
    """Exercise 2: projection onto the line, then onto the plane."""
    return ([2.0, 0.0, 2.0], [2.0, 2.0, 2.0])


def complement_projector(A: np.ndarray) -> np.ndarray:
    """I - A (A^T A)^-1 A^T: projects onto the orthogonal complement of col(A)."""
    A = np.asarray(A, dtype=float)
    P = A @ np.linalg.solve(A.T @ A, A.T)
    return np.eye(A.shape[0]) - P


def polyfit_qr(x: np.ndarray, y: np.ndarray, degree: int) -> np.ndarray:
    """Coefficients w_0..w_degree (lowest power first) of the least-squares polynomial."""
    V = np.vander(np.asarray(x, dtype=float), degree + 1, increasing=True)
    return lstsq_qr(V, y)


def compare_solvers(degree: int, seed: int = 0) -> dict[str, float]:
    """Distances from np.linalg.lstsq's solution, plus the two condition numbers."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, 100)
    A = np.vander(x, degree + 1, increasing=True)
    y = A @ np.ones(degree + 1) + 1e-6 * rng.normal(size=x.size)
    ref = np.linalg.lstsq(A, y, rcond=None)[0]
    normal = np.linalg.solve(A.T @ A, A.T @ y)
    Q, R = gram_schmidt(A)
    naive = np.linalg.solve(R, Q.T @ y)
    return {
        "cond_A": float(np.linalg.cond(A)),
        "cond_AtA": float(np.linalg.cond(A.T @ A)),
        "normal_equations": float(np.linalg.norm(normal - ref)),
        "gs_naive_QTb": float(np.linalg.norm(naive - ref)),
        "lstsq_qr": float(np.linalg.norm(lstsq_qr(A, y) - ref)),
        "numpy_lstsq": 0.0,
    }
