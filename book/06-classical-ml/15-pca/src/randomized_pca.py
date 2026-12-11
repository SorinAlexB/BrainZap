"""Chapter 6.15: randomized SVD (Halko, Martinsson and Tropp 2011) and helpers for incremental PCA."""
from __future__ import annotations

import numpy as np


def randomized_range_finder(A: np.ndarray, size: int, n_power: int = 2, seed: int = 0) -> np.ndarray:
    """An orthonormal matrix Q (m x size) whose columns span (approximately) the top of A's column space.

    Multiply A by a random Gaussian test matrix, then sharpen with n_power rounds of A (A^T Y),
    re-orthonormalizing by QR after every product so rounding does not wipe out small directions.
    """
    rng = np.random.default_rng(seed)
    Y = A @ rng.normal(size=(A.shape[1], size))
    Q, _ = np.linalg.qr(Y)
    for _ in range(n_power):
        Z, _ = np.linalg.qr(A.T @ Q)
        Q, _ = np.linalg.qr(A @ Z)
    return Q


def randomized_svd(A: np.ndarray, k: int, oversample: int = 10, n_power: int = 2, seed: int = 0):
    """Approximate top-k SVD: range finder with k + oversample columns, then an exact SVD of the small matrix Q^T A."""
    Q = randomized_range_finder(A, k + oversample, n_power, seed)
    U_small, s, Vt = np.linalg.svd(Q.T @ A, full_matrices=False)
    return (Q @ U_small)[:, :k], s[:k], Vt[:k]


def randomized_pca(X: np.ndarray, k: int, **kw):
    """PCA by randomized SVD of the centered data. Returns (components k x d, singular values)."""
    Xc = X - X.mean(axis=0)
    _, s, Vt = randomized_svd(Xc, k, **kw)
    return Vt, s


def make_low_rank_plus_noise(m: int = 5000, n: int = 1500, rank: int = 20, noise: float = 0.1, seed: int = 0) -> np.ndarray:
    """A matrix with `rank` strong directions (singular values falling from 300 to 50) plus Gaussian noise."""
    rng = np.random.default_rng(seed)
    U, _ = np.linalg.qr(rng.normal(size=(m, rank)))
    V, _ = np.linalg.qr(rng.normal(size=(n, rank)))
    return (U * np.linspace(300, 50, rank)) @ V.T + noise * rng.normal(size=(m, n))
