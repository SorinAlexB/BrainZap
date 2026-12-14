"""Chapter 6.16: locally linear embedding (Roweis and Saul 2000), written from scratch."""
from __future__ import annotations

import numpy as np

from tsne_scratch import sq_dists


def neighbor_indices(X: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k nearest neighbours of every row, excluding the row itself."""
    D = sq_dists(X)
    np.fill_diagonal(D, np.inf)
    return np.argsort(D, axis=1, kind="stable")[:, :k]


def reconstruction_weights(X: np.ndarray, k: int, reg: float = 1e-3) -> np.ndarray:
    """Weights W (n x n) so that each point is the best affine combination of its k neighbours.

    For point x_i with neighbours N_i: Z = x_j - x_i (j in N_i), local Gram matrix C = Z Z^T,
    solve (C + reg * trace(C) * I) w = 1 and rescale w to sum to 1. The regularizer is needed when
    k exceeds the data dimension, where C is singular. Rows of W are zero outside N_i.
    """
    X = np.asarray(X, float)
    n = len(X)
    nbrs = neighbor_indices(X, k)
    W = np.zeros((n, n))
    for i in range(n):
        Z = X[nbrs[i]] - X[i]
        C = Z @ Z.T
        tr = np.trace(C)
        C = C + np.eye(k) * (reg * tr if tr > 0 else reg)
        w = np.linalg.solve(C, np.ones(k))
        W[i, nbrs[i]] = w / w.sum()
    return W


def lle(X: np.ndarray, n_neighbors: int = 12, n_components: int = 2, reg: float = 1e-3) -> np.ndarray:
    """LLE embedding: the eigenvectors of M = (I - W)^T (I - W) with the smallest eigenvalues,
    skipping the smallest (a constant vector with eigenvalue 0)."""
    W = reconstruction_weights(X, n_neighbors, reg)
    A = np.eye(len(W)) - W
    M = A.T @ A
    _, vecs = np.linalg.eigh(M)                       # ascending eigenvalues
    return vecs[:, 1:n_components + 1]
