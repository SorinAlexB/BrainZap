"""Classical MDS and Isomap from scratch (distance-preserving relatives of t-SNE)."""
from __future__ import annotations

import numpy as np

from tsne_scratch import sq_dists


def classical_mds(D2: np.ndarray, n_components: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Classical (Torgerson) multidimensional scaling.

    D2 is a symmetric matrix of SQUARED dissimilarities. Double centering turns it
    into a Gram matrix B = -1/2 J D2 J with J = I - 11^T/n; the top eigenvectors of B,
    scaled by the square roots of their eigenvalues, are the coordinates.
    Returns (coordinates, eigenvalues of B in decreasing order).
    """
    D2 = np.asarray(D2, float)
    n = len(D2)
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ D2 @ J
    vals, vecs = np.linalg.eigh((B + B.T) / 2)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    top = np.maximum(vals[:n_components], 0.0)
    return vecs[:, :n_components] * np.sqrt(top), vals


def knn_graph(X: np.ndarray, k: int) -> np.ndarray:
    """Symmetric weighted graph: W[i, j] is the Euclidean distance if j is among the
    k nearest neighbours of i OR i is among those of j, and inf otherwise (0 on the diagonal)."""
    D = np.sqrt(sq_dists(X))
    n = len(D)
    Dn = D.copy()
    np.fill_diagonal(Dn, np.inf)
    nbrs = np.argsort(Dn, axis=1)[:, :k]
    W = np.full((n, n), np.inf)
    rows = np.repeat(np.arange(n), k)
    W[rows, nbrs.ravel()] = D[rows, nbrs.ravel()]
    W = np.minimum(W, W.T)
    np.fill_diagonal(W, 0.0)
    return W


def floyd_warshall(W: np.ndarray) -> np.ndarray:
    """All-pairs shortest path lengths, O(n^3) with the inner two loops vectorized."""
    D = np.array(W, float)
    for k in range(len(D)):
        np.minimum(D, D[:, k:k + 1] + D[k:k + 1, :], out=D)
    return D


def isomap(X: np.ndarray, n_neighbors: int = 10, n_components: int = 2) -> np.ndarray:
    """Isomap (Tenenbaum, de Silva and Langford 2000): classical MDS on graph geodesic
    distances. Raises ValueError if the neighbour graph is disconnected."""
    G = floyd_warshall(knn_graph(X, n_neighbors))
    if np.isinf(G).any():
        raise ValueError("neighbour graph is disconnected; increase n_neighbors")
    Y, _ = classical_mds(G ** 2, n_components)
    return Y


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation (no tie handling; fine for continuous data)."""
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])
