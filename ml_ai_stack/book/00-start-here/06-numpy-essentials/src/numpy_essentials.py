"""Loop versions and vectorized versions of everyday array operations (chapter 0.6).

Each `*_loops` function spells out the computation with plain Python loops;
its partner does the same with NumPy array operations. Tests check they agree.
"""
from __future__ import annotations

import numpy as np


def standardize_loops(X: list[list[float]]) -> list[list[float]]:
    """Subtract each column's mean and divide by its standard deviation (ddof=0)."""
    n, d = len(X), len(X[0])
    out = [[0.0] * d for _ in range(n)]
    for j in range(d):
        col = [X[i][j] for i in range(n)]
        mu = sum(col) / n
        sd = (sum((v - mu) ** 2 for v in col) / n) ** 0.5
        for i in range(n):
            out[i][j] = (X[i][j] - mu) / sd
    return out


def standardize(X: np.ndarray) -> np.ndarray:
    """Vectorized: column means and stds have shape (d,) and broadcast over the rows."""
    X = np.asarray(X, dtype=float)
    return (X - X.mean(axis=0)) / X.std(axis=0)


def pairwise_sq_dists_loops(A: list[list[float]], B: list[list[float]]) -> list[list[float]]:
    """D[i][j] = sum over k of (A[i][k] - B[j][k])**2."""
    return [[sum((a - b) ** 2 for a, b in zip(row_a, row_b)) for row_b in B] for row_a in A]


def pairwise_sq_dists(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Vectorized with the identity |a - b|^2 = |a|^2 + |b|^2 - 2 a.b.

    This needs memory for the (n, m) result only, not the (n, m, d) array of
    differences. Rounding can make tiny results slightly negative, so clip at 0.
    """
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    sq_a = (A ** 2).sum(axis=1)[:, None]   # shape (n, 1)
    sq_b = (B ** 2).sum(axis=1)[None, :]   # shape (1, m)
    return np.maximum(sq_a + sq_b - 2 * A @ B.T, 0.0)


def softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    """exp(z) / sum(exp(z)) along `axis`, shifted by the max so exp never overflows."""
    z = np.asarray(z, dtype=float)
    e = np.exp(z - z.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def one_hot(labels: np.ndarray, n_classes: int) -> np.ndarray:
    """Row i is all zeros except a 1 in column labels[i]."""
    labels = np.asarray(labels)
    out = np.zeros((labels.size, n_classes))
    out[np.arange(labels.size), labels] = 1.0
    return out


def matmul_loops(A: list[list[float]], B: list[list[float]]) -> list[list[float]]:
    """C[i][j] = sum over k of A[i][k] * B[k][j], with three nested loops."""
    n, inner, m = len(A), len(B), len(B[0])
    if len(A[0]) != inner:
        raise ValueError("inner dimensions differ")
    return [[sum(A[i][k] * B[k][j] for k in range(inner)) for j in range(m)] for i in range(n)]
