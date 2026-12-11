"""Reference solutions for the chapter 6.14 exercises.

Exercise 1 (by hand). Points 0, 1, 4, 5 with clusters {0, 1} and {4, 5}.
Point 0: a = 1, b = (4 + 5)/2 = 4.5, s = 3.5/4.5 = 0.7778.
Point 1: a = 1, b = (3 + 4)/2 = 3.5, s = 2.5/3.5 = 0.7143.
By symmetry points 5 and 4 have the same values, so the silhouette score is
(0.7778 + 0.7143)/2 = 0.7460. Moving point 1 into the other cluster gives it
a = mean(3, 4) = 3.5 and b = 1, so s = (1 - 3.5)/3.5 = -0.714: negative means
"closer to another cluster than to its own".

Exercise 3 (reading the plot). On the Step 5 data (300 moon points plus 20
uniform noise points), the sorted 5-distances stay below about 0.2 for roughly
95% of the points (median 0.09, 90th percentile 0.15) and then shoot up to
0.3-1.8 for the last 15 or so, which are the scattered noise points. The bend
sits near 0.2, which agrees with the eps = 0.2 used in the chapter.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import adjusted_rand_score

from clustering_scratch import inertia, kmeans, pairwise_sq_dists


def lloyd_history(X: np.ndarray, init_centers: np.ndarray, max_iter: int = 100) -> list[float]:
    """Inertia after every assignment step and every update step of Lloyd's
    algorithm, in order. The list never increases."""
    X = np.asarray(X, float)
    centers = np.array(init_centers, dtype=float)
    hist, labels = [], None
    for _ in range(max_iter):
        new_labels = np.argmin(pairwise_sq_dists(X, centers), axis=1)
        hist.append(inertia(X, centers, new_labels))
        if labels is not None and np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for j in range(len(centers)):
            if np.any(labels == j):
                centers[j] = X[labels == j].mean(axis=0)
        hist.append(inertia(X, centers, labels))
    return hist


def k_distance(X: np.ndarray, k: int) -> np.ndarray:
    """Distance from every point to its k-th nearest neighbour, counting the
    point itself as the first (the convention of DBSCAN's min_samples),
    sorted ascending. Plot it and look for the bend to choose eps."""
    D = np.sqrt(pairwise_sq_dists(X, X))
    return np.sort(np.sort(D, axis=1)[:, k - 1])


def kmeans_stability(X: np.ndarray, k: int, n_boot: int = 10, seed: int = 0) -> float:
    """Mean ARI between the k-means labels on the full data and the labels
    obtained by fitting on a bootstrap sample and assigning every point to the
    nearest bootstrap center. Near 1: stable clusters. Much lower: the
    clustering is an artefact of the particular sample."""
    rng = np.random.default_rng(seed)
    X = np.asarray(X, float)
    _, ref, _ = kmeans(X, k, n_init=5, seed=seed)
    scores = []
    for b in range(n_boot):
        idx = rng.integers(0, len(X), len(X))
        centers, _, _ = kmeans(X[idx], k, n_init=5, seed=seed + b + 1)
        lab = np.argmin(pairwise_sq_dists(X, centers), axis=1)
        scores.append(adjusted_rand_score(ref, lab))
    return float(np.mean(scores))


def cut_tree(merges: list[tuple[int, int, float, int]], n: int, height: float) -> np.ndarray:
    """Flat clusters from a merge list (as returned by `agglomerative`): apply
    every merge with height <= `height`, then number the groups 0..k-1 in order
    of first appearance. Matches scipy's fcluster(Z, height, 'distance') up to
    relabelling."""
    parent = list(range(2 * n - 1))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for step, (a, b, h, _) in enumerate(merges):
        if h <= height:
            new = n + step
            parent[find(a)] = new
            parent[find(b)] = new
    roots = [find(i) for i in range(n)]
    order: dict[int, int] = {}
    return np.array([order.setdefault(r, len(order)) for r in roots])
