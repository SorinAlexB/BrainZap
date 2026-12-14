"""Chapter 3.6: the multivariate Gaussian from scratch.

Cholesky factorisation, density via triangular solves, sampling x = mu + L z,
marginals, conditionals, and the Mahalanobis distance.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def cholesky(A: np.ndarray) -> np.ndarray:
    """Lower-triangular L with L L^T = A, for symmetric positive definite A.

    Cholesky-Banachiewicz order: fill L row by row. Raises ValueError if A is
    not symmetric or not positive definite.
    """
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    if A.shape != (n, n) or not np.allclose(A, A.T):
        raise ValueError("A must be a symmetric square matrix")
    L = np.zeros_like(A)
    for i in range(n):
        for j in range(i + 1):
            s = A[i, j] - L[i, :j] @ L[j, :j]
            if i == j:
                if s <= 0:
                    raise ValueError("matrix is not positive definite")
                L[i, i] = math.sqrt(s)
            else:
                L[i, j] = s / L[j, j]
    return L


def solve_lower(L: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve L y = b for lower-triangular L by forward substitution (b may be (n,) or (n, k))."""
    L = np.asarray(L, dtype=float)
    b = np.asarray(b, dtype=float)
    y = np.zeros_like(b)
    for i in range(L.shape[0]):
        y[i] = (b[i] - L[i, :i] @ y[:i]) / L[i, i]
    return y


def mahalanobis(x: np.ndarray, mu: np.ndarray, Sigma: np.ndarray) -> np.ndarray:
    """Mahalanobis distance sqrt((x - mu)^T Sigma^{-1} (x - mu)); x may be (d,) or (n, d)."""
    L = cholesky(Sigma)
    diff = np.atleast_2d(np.asarray(x, dtype=float) - mu)        # (n, d)
    z = solve_lower(L, diff.T)                                   # (d, n): L z = x - mu
    d = np.sqrt((z ** 2).sum(axis=0))
    return d if np.ndim(x) > 1 else d[0]


def mvn_logpdf(x: np.ndarray, mu: np.ndarray, Sigma: np.ndarray) -> np.ndarray:
    """log N(x | mu, Sigma) = -(d log 2pi + log det Sigma + Mahalanobis^2) / 2."""
    mu = np.asarray(mu, dtype=float)
    d = mu.size
    L = cholesky(Sigma)
    log_det = 2.0 * np.log(np.diag(L)).sum()
    m2 = mahalanobis(x, mu, Sigma) ** 2
    return -0.5 * (d * math.log(2 * math.pi) + log_det + m2)


def mvn_pdf(x: np.ndarray, mu: np.ndarray, Sigma: np.ndarray) -> np.ndarray:
    """N(x | mu, Sigma)."""
    return np.exp(mvn_logpdf(x, mu, Sigma))


def sample_mvn(mu: np.ndarray, Sigma: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    """n samples (rows) from N(mu, Sigma) as mu + L z with z ~ N(0, I) and L L^T = Sigma."""
    mu = np.asarray(mu, dtype=float)
    L = cholesky(Sigma)
    z = np.random.default_rng(seed).standard_normal((n, mu.size))
    return mu + z @ L.T


def marginal(mu: np.ndarray, Sigma: np.ndarray, idx: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """Marginal of the coordinates idx: just pick the sub-vector and sub-matrix."""
    idx = list(idx)
    mu, Sigma = np.asarray(mu, dtype=float), np.asarray(Sigma, dtype=float)
    return mu[idx], Sigma[np.ix_(idx, idx)]


def conditional(mu: np.ndarray, Sigma: np.ndarray, idx_a: Sequence[int], idx_b: Sequence[int],
                x_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Parameters of p(x_a | x_b) for a joint Gaussian.

    mean = mu_a + S_ab S_bb^{-1} (x_b - mu_b),  cov = S_aa - S_ab S_bb^{-1} S_ba.
    Uses solves with S_bb instead of forming its inverse.
    """
    a, b = list(idx_a), list(idx_b)
    mu, Sigma = np.asarray(mu, dtype=float), np.asarray(Sigma, dtype=float)
    S_aa, S_ab, S_bb = Sigma[np.ix_(a, a)], Sigma[np.ix_(a, b)], Sigma[np.ix_(b, b)]
    K = np.linalg.solve(S_bb, S_ab.T).T                 # S_ab S_bb^{-1}
    mean = mu[a] + K @ (np.asarray(x_b, dtype=float) - mu[b])
    cov = S_aa - K @ S_ab.T
    return mean, cov


def linear_transform(mu: np.ndarray, Sigma: np.ndarray, A: np.ndarray,
                     b: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Parameters of A x + b when x ~ N(mu, Sigma): (A mu + b, A Sigma A^T)."""
    A = np.asarray(A, dtype=float)
    m = A @ np.asarray(mu, dtype=float)
    if b is not None:
        m = m + b
    return m, A @ np.asarray(Sigma, dtype=float) @ A.T


def ellipse_axes(Sigma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Principal axes of the density contours: (half-lengths sqrt(eigenvalues), unit eigenvectors as columns)."""
    vals, vecs = np.linalg.eigh(np.asarray(Sigma, dtype=float))
    return np.sqrt(vals), vecs


def gaussian_product(a, A, b, B) -> tuple[np.ndarray, np.ndarray]:
    """N(x|a, A) N(x|b, B) = N(a|b, A+B) N(x|c, C): returns (c, C) with C = (A^-1 + B^-1)^-1 and
    c = C (A^-1 a + B^-1 b) (precision-weighted average)."""
    a, b, A, B = (np.asarray(v, dtype=float) for v in (a, b, A, B))
    C = np.linalg.inv(np.linalg.inv(A) + np.linalg.inv(B))
    c = C @ (np.linalg.solve(A, a) + np.linalg.solve(B, b))
    return c, C


def mixture_moments(weights, means, variances) -> tuple[float, float]:
    """Mean and variance of sum_k w_k N(mu_k, var_k) (scalar components), via the law of total variance."""
    w, m, v = (np.asarray(t, dtype=float) for t in (weights, means, variances))
    mean = float(w @ m)
    return mean, float(w @ v + w @ (m - mean) ** 2)


def mixture_pdf(x, weights, means, variances) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return sum(w * np.exp(-0.5 * (x - m) ** 2 / v) / np.sqrt(2 * np.pi * v)
               for w, m, v in zip(weights, means, variances))


def invert_linear_map_gaussian(A, mean_y, cov_y) -> tuple[np.ndarray, np.ndarray]:
    """For a tall full-column-rank A, x_hat = A^+ y with y ~ N(mean_y, cov_y) is Gaussian:
    returns (A^+ mean_y, A^+ cov_y A^+T)."""
    Ap = np.linalg.pinv(np.asarray(A, dtype=float))
    return Ap @ mean_y, Ap @ cov_y @ Ap.T
