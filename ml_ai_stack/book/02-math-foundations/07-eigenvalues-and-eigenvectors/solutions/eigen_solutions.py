"""Reference solutions for the chapter 2.7 exercises.

Exercise 1. tr = 7, det = 12 - 2 = 10, so lambda^2 - 7 lambda + 10 = (lambda - 5)(lambda - 2).
lambda = 5: A - 5I = [[-1, 1], [2, -2]], eigenvector (1, 1).
lambda = 2: A - 2I = [[2, 1], [2, 1]], eigenvector (1, -2).
5 + 2 = 7 = trace, 5 * 2 = 10 = det. (1, 1) . (1, -2) = -1, not orthogonal; A is
not symmetric, so the spectral theorem does not apply.

Exercise 2. (A + cI) v = lambda v + c v = (lambda + c) v. A^k v = A^(k-1) (lambda v)
= ... = lambda^k v. If A is invertible, lambda != 0 (else Av = 0 with v != 0), and
v = A^-1 A v = lambda A^-1 v, so A^-1 v = (1/lambda) v. For triangular T,
T - lambda I is triangular with diagonal t_ii - lambda, and its determinant is the
product of the diagonal, which is zero exactly when lambda = some t_ii.

Exercise 3. The eigenvalues of (A - sigma I)^-1 are 1/(lambda_i - sigma). The
factor per step is |lambda_closest - sigma| / |lambda_second_closest - sigma|, so a
shift close to the target eigenvalue converges very fast.

Exercise 4. h_T = W^T h_0 = sum_i c_i lambda_i^T q_i, dominated by rho^T. Backprop
through time multiplies gradients by W^T (here W itself, W symmetric) once per step,
so the same factor rho^T makes gradients explode (rho > 1) or vanish (rho < 1).

Exercise 5. With the jump, every entry of the transition matrix is at least
(1 - d)/n > 0. A positive stochastic matrix has eigenvalue 1 with a unique positive
left eigenvector, and every other eigenvalue has absolute value at most d
(Perron-Frobenius), so power iteration converges, with error shrinking like d^k.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

from eigen_scratch import power_iteration, stationary_distribution


def hand_answers() -> dict:
    """Exercise 1: eigenvalues (descending) and matching eigenvectors."""
    return {"eigenvalues": [5.0, 2.0], "eigenvectors": [[1.0, 1.0], [1.0, -2.0]], "orthogonal": False}


def predicted_spectra(eigs: Sequence[complex], c: float, k: int) -> dict[str, np.ndarray]:
    """Eigenvalues of A + cI, A^k and A^-1 given the eigenvalues of A."""
    e = np.asarray(eigs, dtype=complex)
    return {"shift": e + c, "power": e ** k, "inverse": 1.0 / e}


def inverse_iteration(A: np.ndarray, sigma: float, max_iter: int = 500, tol: float = 1e-13,
                      seed: int = 0) -> tuple[float, np.ndarray]:
    """Eigenvalue of A closest to sigma, with a unit eigenvector."""
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    M = A - sigma * np.eye(n)
    x = np.random.default_rng(seed).normal(size=n)
    x /= np.linalg.norm(x)
    for _ in range(max_iter):
        y = np.linalg.solve(M, x)
        y /= np.linalg.norm(y)
        if y @ x < 0:
            y = -y
        done = np.linalg.norm(y - x) < tol
        x = y
        if done:
            break
    return float(x @ A @ x), x


def scale_to_spectral_radius(W: np.ndarray, rho: float) -> np.ndarray:
    """Rescale symmetric W so its largest |eigenvalue| equals rho."""
    lam, _, _ = power_iteration(W, max_iter=10_000)
    return np.asarray(W, dtype=float) * (rho / abs(lam))


def hidden_norms(W: np.ndarray, h0: np.ndarray, T: int) -> list[float]:
    """||h_t|| for t = 0..T under h_t = W h_(t-1)."""
    h = np.asarray(h0, dtype=float)
    out = [float(np.linalg.norm(h))]
    for _ in range(T):
        h = W @ h
        out.append(float(np.linalg.norm(h)))
    return out


def pagerank(edges: Iterable[tuple[int, int]], n: int, d: float = 0.85) -> np.ndarray:
    """PageRank scores (summing to 1) for a directed graph on nodes 0..n-1."""
    links = np.zeros((n, n))
    for i, j in edges:
        links[i, j] = 1.0
    P = np.empty((n, n))
    for i in range(n):
        out = links[i].sum()
        follow = links[i] / out if out > 0 else np.full(n, 1.0 / n)
        P[i] = d * follow + (1 - d) / n
    return stationary_distribution(P)
