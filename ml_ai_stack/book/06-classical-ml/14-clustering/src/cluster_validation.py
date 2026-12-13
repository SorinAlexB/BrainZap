"""Tools for reading and validating clusterings: dendrogram heights, inversions, stability, PCs.

The data generators build small problems whose right answer is known, so each tool can be checked.
"""
from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import cophenet, dendrogram
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score

from clustering_scratch import kmeans


def adjacent_leaf_heights(Z: np.ndarray):
    """For the leaf order a dendrogram is drawn in, the fusion height of each neighbouring pair.

    Returns (leaf order, heights). Neighbours in the drawing are not necessarily close: the height
    at which two leaves first share a cluster is what measures their dissimilarity.
    """
    order = dendrogram(Z, no_plot=True)["leaves"]
    C = squareform(cophenet(Z))
    return order, np.array([C[a, b] for a, b in zip(order[:-1], order[1:])])


def inversions(Z: np.ndarray) -> np.ndarray:
    """Indices of merges whose height is lower than the height of an earlier merge they build on."""
    n = Z.shape[0] + 1
    bad = []
    for i, (a, b, h, _) in enumerate(Z):
        for child in (int(a), int(b)):
            if child >= n and Z[child - n, 2] > h + 1e-12:
                bad.append(i)
                break
    return np.array(bad, dtype=int)


def make_profiles(rng: np.random.Generator, per_cell: int = 3, noise: float = 0.4):
    """Shoppers' item-count profiles: two preference shapes, each at a low and a high volume."""
    shapes = np.array([[5, 1, 1, 5, 1, 1, 5, 1], [1, 5, 5, 1, 1, 5, 1, 1]], float)
    rows, shape, volume = [], [], []
    for s in range(2):
        for v in (1.0, 10.0):
            for _ in range(per_cell):
                rows.append(v * shapes[s] + rng.normal(0, noise, shapes.shape[1]))
                shape.append(s)
                volume.append(int(v))
    return np.array(rows), np.array(shape), np.array(volume)


def make_segments(rng: np.random.Generator, n: int = 150):
    """Two customer segments that differ in purchase frequency; the item count is a large-scale nuisance."""
    seg = rng.integers(0, 2, n)
    count = rng.normal(30, 12, n)
    freq = rng.normal(1 + seg, 0.25, n)
    return np.column_stack([count, freq]), seg


def triangle_blobs(rng: np.random.Generator, per: int = 60):
    """Three Gaussian blobs at the corners of an equilateral triangle: true k is 3, and k = 2 is ambiguous
    (any two of the three blobs can be merged)."""
    centers = np.array([[0, 0], [6, 0], [3, 5.2]], float)
    return np.vstack([c + rng.standard_normal((per, 2)) for c in centers])


def subsample_stability(X: np.ndarray, k: int, rng: np.random.Generator, n_sub: int = 30, frac: float = 0.8) -> float:
    """Mean adjusted Rand index between a k-means clustering of each subsample and the full-data one."""
    full = kmeans(X, k, n_init=5, seed=0)[1]
    scores = []
    for _ in range(n_sub):
        idx = rng.choice(len(X), int(frac * len(X)), replace=False)
        lab = kmeans(X[idx], k, n_init=3, seed=0)[1]
        scores.append(adjusted_rand_score(full[idx], lab))
    return float(np.mean(scores))


def make_expression(rng: np.random.Generator, per_group: int = 20, p: int = 1000, n_informative: int = 40,
                    shift: float = 1.0):
    """Gene-expression-like data: three groups, each raised on its own block of genes, all else noise."""
    g = np.repeat([0, 1, 2], per_group)
    X = rng.standard_normal((g.size, p))
    for c in range(3):
        X[g == c, c * n_informative:(c + 1) * n_informative] += shift
    return X, g


def pc_scores(X: np.ndarray, m: int) -> np.ndarray:
    """Scores on the first m principal components (the data are centered first)."""
    U, s, _ = np.linalg.svd(X - X.mean(axis=0), full_matrices=False)
    return U[:, :m] * s[:m]
