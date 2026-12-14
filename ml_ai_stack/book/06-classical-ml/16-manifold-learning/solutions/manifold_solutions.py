"""Reference solutions for the chapter 6.16 exercises.

Exercise 1 (classical MDS by hand). Distances d12 = 3, d13 = 4, d23 = 5 form a
right triangle (3-4-5), which is Euclidean, so B = -1/2 J D2 J has two positive
eigenvalues and one zero eigenvalue, and the two-dimensional coordinates
reproduce the three distances exactly. The coordinates are determined only up
to rotation, reflection and translation; their pairwise distances are not.

Exercise 2 (perplexity). exp(H) of a uniform distribution over k outcomes is k.
For (1/2, 1/4, 1/4) the entropy in nats is 1.5 log 2, so the perplexity is
2**1.5 = 2.83: "between two and three equally likely neighbours".

Exercise 3 (outliers). Row sums of the symmetrized P are
sum_j p_ij = (1 + sum_j p_{i|j}) / (2n) >= 1 / (2n), because p_{.|i} sums to 1
and p_{i|j} >= 0. Even a point that nobody picks as a neighbour keeps weight
1/(2n), so it still takes part in the cost and is not thrown away.

Exercise 4 (connectivity). For a k-nearest-neighbour graph made undirected, the
smallest k with a finite geodesic distance between all pairs is a lower bound on
a usable k; the usable k is usually a bit larger (the graph must also avoid
shortcuts). On a 600-point Swiss roll this minimum is 4.

Exercise 5 (UMAP weights). With rho_i the distance to the nearest neighbour,
sigma_i solves sum_j exp(-(d_ij - rho_i)/sigma_i) = log2 k over the k neighbours.
The nearest neighbour always gets weight exp(0) = 1, so no point is isolated.
The fuzzy union w = a + b - a b is the probability that at least one of two
independent directed edges with probabilities a and b exists.
"""
from __future__ import annotations

import numpy as np

from isomap_scratch import classical_mds, knn_graph, floyd_warshall
from tsne_scratch import joint_probabilities, sq_dists


def triangle_mds() -> tuple[np.ndarray, float]:
    """Exercise 1: embed the 3-4-5 triangle; returns (coordinates, max distance error)."""
    D = np.array([[0.0, 3.0, 4.0], [3.0, 0.0, 5.0], [4.0, 5.0, 0.0]])
    Y, _ = classical_mds(D ** 2, 2)
    err = np.abs(np.sqrt(sq_dists(Y)) - D).max()
    return Y, float(err)


def perplexity(p: np.ndarray) -> float:
    """Exercise 2: exp of the Shannon entropy (natural log) of a probability vector."""
    p = np.asarray(p, float)
    p = p[p > 0]
    return float(np.exp(-np.sum(p * np.log(p))))


def min_row_sum_ratio(X: np.ndarray, perplexity_value: float = 5.0) -> float:
    """Exercise 3: smallest row sum of the symmetrized P, divided by 1/(2n). At least 1."""
    P = joint_probabilities(X, perplexity_value)
    np.fill_diagonal(P, 0.0)
    return float(P.sum(axis=1).min() * 2 * len(X))


def smallest_connected_k(X: np.ndarray, k_max: int = 30) -> int:
    """Exercise 4: smallest k whose symmetrized kNN graph is connected."""
    for k in range(1, k_max + 1):
        if np.isfinite(floyd_warshall(knn_graph(X, k))).all():
            return k
    raise ValueError("no connected graph up to k_max")


def umap_fuzzy_graph(X: np.ndarray, n_neighbors: int = 10, tol: float = 1e-8) -> np.ndarray:
    """Exercise 5: symmetric fuzzy graph weights in [0, 1] as described in the chapter."""
    X = np.asarray(X, float)
    n = len(X)
    D = np.sqrt(sq_dists(X))
    np.fill_diagonal(D, np.inf)
    nbrs = np.argsort(D, axis=1)[:, :n_neighbors]
    target = np.log2(n_neighbors)
    W = np.zeros((n, n))
    for i in range(n):
        d = D[i, nbrs[i]]
        rho = d[0]
        shifted = d - rho
        lo, hi = 1e-12, 1e6
        for _ in range(200):                      # bisection on sigma (sum decreases as sigma shrinks)
            sigma = (lo + hi) / 2
            total = np.exp(-shifted / sigma).sum()
            if abs(total - target) < tol:
                break
            if total > target:
                hi = sigma
            else:
                lo = sigma
        W[i, nbrs[i]] = np.exp(-shifted / sigma)
    return W + W.T - W * W.T
