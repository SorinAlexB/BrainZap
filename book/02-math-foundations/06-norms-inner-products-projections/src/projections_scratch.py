"""Norms, inner products, projections and Gram-Schmidt from chapter 2.6."""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def lp_norm(x: Sequence[float], p: float = 2) -> float:
    """(sum |x_i|^p)^(1/p) for p >= 1; p = inf gives max |x_i|."""
    if p == math.inf:
        return max((abs(v) for v in x), default=0.0)
    if p < 1:
        raise ValueError("p must be >= 1 for a norm")
    return sum(abs(v) ** p for v in x) ** (1.0 / p)


def inner(x: Sequence[float], y: Sequence[float], M: Sequence[Sequence[float]] | None = None) -> float:
    """<x, y> = x^T y, or x^T M y for a symmetric positive definite M."""
    if len(x) != len(y):
        raise ValueError("length mismatch")
    if M is None:
        return sum(a * b for a, b in zip(x, y))
    return sum(x[i] * M[i][j] * y[j] for i in range(len(x)) for j in range(len(y)))


def project_onto_line(x: Sequence[float], a: Sequence[float]) -> list[float]:
    """Closest point to x on the line through 0 and a: (a.x / a.a) a."""
    aa = inner(a, a)
    if aa == 0:
        raise ValueError("a must be nonzero")
    c = inner(a, x) / aa
    return [c * v for v in a]


def gram_schmidt(A: np.ndarray, modified: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """QR factorization of an m x n matrix (m >= n, independent columns) by Gram-Schmidt.

    Returns Q (m x n, orthonormal columns) and R (n x n, upper triangular) with A = Q R.
    modified=False is the classical version, which loses orthogonality on
    nearly dependent columns.
    """
    A = np.asarray(A, dtype=float)
    m, n = A.shape
    Q = np.zeros((m, n))
    R = np.zeros((n, n))
    for j in range(n):
        v = A[:, j].copy()
        for i in range(j):
            # classical: coefficient from the ORIGINAL column; modified: from the
            # partly orthogonalized v, which re-removes rounding errors as it goes
            R[i, j] = Q[:, i] @ (v if modified else A[:, j])
            v -= R[i, j] * Q[:, i]
        R[j, j] = np.linalg.norm(v)
        if R[j, j] <= 1e-14 * max(1.0, np.linalg.norm(A[:, j])):
            raise ValueError(f"column {j} is (numerically) dependent on the previous ones")
        Q[:, j] = v / R[j, j]
    return Q, R


def projection_matrix(A: np.ndarray) -> np.ndarray:
    """P = Q Q^T, the orthogonal projector onto the column space of A (independent columns)."""
    Q, _ = gram_schmidt(A)
    return Q @ Q.T


def lstsq_qr(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Least-squares solution of A x ~ b by modified Gram-Schmidt.

    b is treated as an extra column of A: each time a q_j is ready, its component
    is removed from b too (c_j = q_j . b_current). This equals running MGS on the
    augmented matrix [A | b], and is far more accurate than forming Q^T b with an
    already computed, slightly non-orthogonal Q.
    """
    Q, R = gram_schmidt(A)
    r = np.asarray(b, dtype=float).copy()
    n = R.shape[0]
    c = np.zeros(n)
    for j in range(n):
        c[j] = Q[:, j] @ r
        r -= c[j] * Q[:, j]
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (c[i] - R[i, i + 1:] @ x[i + 1:]) / R[i, i]
    return x
