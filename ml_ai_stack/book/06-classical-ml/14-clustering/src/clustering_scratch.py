"""Clustering from scratch: k-means (Lloyd + k-means++), agglomerative
hierarchical clustering, DBSCAN, and the silhouette score.

All distances are Euclidean.
"""
from __future__ import annotations

import numpy as np


def pairwise_sq_dists(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Matrix of squared Euclidean distances ||a_i - b_j||^2."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    sq = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    return np.maximum(sq, 0.0)


def inertia(X: np.ndarray, centers: np.ndarray, labels: np.ndarray) -> float:
    """Within-cluster sum of squared distances to the assigned center."""
    return float(((np.asarray(X, float) - centers[labels]) ** 2).sum())


def kmeans_plusplus_init(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """k-means++ seeding: first center uniformly at random, each next center
    sampled with probability proportional to D(x)^2, the squared distance to
    the nearest center chosen so far."""
    X = np.asarray(X, float)
    n = len(X)
    centers = [X[rng.integers(n)]]
    d2 = pairwise_sq_dists(X, centers[0][None]).ravel()
    for _ in range(1, k):
        probs = d2 / d2.sum()
        centers.append(X[rng.choice(n, p=probs)])
        d2 = np.minimum(d2, pairwise_sq_dists(X, centers[-1][None]).ravel())
    return np.array(centers)


def lloyd(X: np.ndarray, init_centers: np.ndarray, max_iter: int = 300, tol: float = 0.0):
    """Lloyd's algorithm from given starting centers.

    Alternates (1) assign each point to its nearest center, (2) move each
    center to the mean of its points. Stops when the assignment no longer
    changes or the centers move less than tol (squared shift).
    Returns (centers, labels, inertia, n_iter). An empty cluster keeps its
    previous center.
    """
    X = np.asarray(X, float)
    centers = np.array(init_centers, dtype=float)
    labels = None
    for it in range(1, max_iter + 1):
        new_labels = np.argmin(pairwise_sq_dists(X, centers), axis=1)
        if labels is not None and np.array_equal(new_labels, labels):
            break
        labels = new_labels
        new_centers = centers.copy()
        for j in range(len(centers)):
            members = X[labels == j]
            if len(members):
                new_centers[j] = members.mean(axis=0)
        shift = ((new_centers - centers) ** 2).sum()
        centers = new_centers
        if shift <= tol:
            labels = np.argmin(pairwise_sq_dists(X, centers), axis=1)
            break
    return centers, labels, inertia(X, centers, labels), it


def kmeans(X: np.ndarray, k: int, n_init: int = 10, seed: int = 0, max_iter: int = 300):
    """Best of n_init runs of Lloyd's algorithm with k-means++ seeding.
    Returns (centers, labels, inertia)."""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        c, lab, inert, _ = lloyd(X, kmeans_plusplus_init(X, k, rng), max_iter=max_iter)
        if best is None or inert < best[2]:
            best = (c, lab, inert)
    return best


def agglomerative(X: np.ndarray, n_clusters: int, linkage: str = "average"):
    """Bottom-up hierarchical clustering with the Lance-Williams update.

    linkage: 'single' (min distance), 'complete' (max), 'average' (mean of all
    pairs) or 'ward' (merge that least increases total within-cluster variance).
    Returns (labels, merges) where merges is a list of (i, j, height, new_size)
    for the full tree, like scipy's linkage matrix (cluster ids >= n are merged
    clusters). labels cut the tree into n_clusters groups, numbered 0..k-1 in
    order of first appearance.
    """
    if linkage not in ("single", "complete", "average", "ward"):
        raise ValueError(f"unknown linkage {linkage!r}")
    X = np.asarray(X, float)
    n = len(X)
    D = pairwise_sq_dists(X, X)
    if linkage != "ward":
        D = np.sqrt(D)                       # Ward works on squared distances
    np.fill_diagonal(D, np.inf)
    size = np.ones(n, dtype=int)
    cluster_id = np.arange(n)                # current id of the cluster in each slot
    active = np.ones(n, dtype=bool)
    members = {i: [i] for i in range(n)}
    merges = []
    labels_at_k = None
    for step in range(n - 1):
        if active.sum() == n_clusters:
            labels_at_k = _labels_from_members(members, active, n)
        Dm = np.where(active[:, None] & active[None, :], D, np.inf)
        a, b = np.unravel_index(np.argmin(Dm), Dm.shape)
        a, b = min(a, b), max(a, b)
        d_ab = D[a, b]
        na, nb = size[a], size[b]
        for c in np.flatnonzero(active):
            if c in (a, b):
                continue
            if linkage == "single":
                D[a, c] = min(D[a, c], D[b, c])
            elif linkage == "complete":
                D[a, c] = max(D[a, c], D[b, c])
            elif linkage == "average":
                D[a, c] = (na * D[a, c] + nb * D[b, c]) / (na + nb)
            else:                            # ward, on squared distances
                nc = size[c]
                t = na + nb + nc
                D[a, c] = ((na + nc) * D[a, c] + (nb + nc) * D[b, c] - nc * d_ab) / t
            D[c, a] = D[a, c]
        height = float(np.sqrt(d_ab)) if linkage == "ward" else float(d_ab)
        merges.append((int(cluster_id[a]), int(cluster_id[b]), height, int(na + nb)))
        size[a] = na + nb
        active[b] = False
        D[b, :] = D[:, b] = np.inf
        members[a] = members[a] + members.pop(b)
        cluster_id[a] = n + step
    if labels_at_k is None:                  # n_clusters == 1
        labels_at_k = np.zeros(n, dtype=int)
    return labels_at_k, merges


def _labels_from_members(members: dict, active: np.ndarray, n: int) -> np.ndarray:
    raw = np.empty(n, dtype=int)
    for slot in np.flatnonzero(active):
        raw[members[slot]] = slot
    _, first = np.unique(raw, return_index=True)
    order = {raw[i]: r for r, i in enumerate(sorted(first))}
    return np.array([order[v] for v in raw])


def dbscan(X: np.ndarray, eps: float, min_samples: int = 5) -> np.ndarray:
    """DBSCAN. A core point has at least min_samples points (itself included)
    within distance eps. Clusters are grown from core points through
    eps-neighbourhoods; border points join the first cluster that reaches them.
    Returns labels with -1 for noise."""
    X = np.asarray(X, float)
    n = len(X)
    neigh = [np.flatnonzero(row <= eps * eps) for row in pairwise_sq_dists(X, X)]
    core = np.array([len(nb) >= min_samples for nb in neigh])
    labels = np.full(n, -1)
    cluster = 0
    for i in range(n):
        if labels[i] != -1 or not core[i]:
            continue
        labels[i] = cluster
        stack = [i]
        while stack:
            p = stack.pop()
            for q in neigh[p]:
                if labels[q] == -1:
                    labels[q] = cluster
                    if core[q]:
                        stack.append(q)
        cluster += 1
    return labels


def silhouette_samples(X: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Silhouette s(i) = (b - a) / max(a, b), where a is the mean distance to the
    other members of i's cluster and b the smallest mean distance to another
    cluster. Points in singleton clusters get 0, as in scikit-learn."""
    X = np.asarray(X, float)
    labels = np.asarray(labels)
    ks = np.unique(labels)
    if len(ks) < 2:
        raise ValueError("silhouette needs at least 2 clusters")
    D = np.sqrt(pairwise_sq_dists(X, X))
    s = np.zeros(len(X))
    for i in range(len(X)):
        own = labels == labels[i]
        n_own = own.sum()
        if n_own == 1:
            continue
        a = D[i, own].sum() / (n_own - 1)
        b = min(D[i, labels == k].mean() for k in ks if k != labels[i])
        s[i] = (b - a) / max(a, b)
    return s


def silhouette_score(X: np.ndarray, labels: np.ndarray) -> float:
    return float(silhouette_samples(X, labels).mean())


# ---------- spectral clustering ----------

def spectral_clustering(X: np.ndarray, n_clusters: int, gamma: float, seed: int = 0) -> np.ndarray:
    """Normalized spectral clustering (Ng, Jordan and Weiss 2001).

    1. Affinity W_ij = exp(-gamma ||x_i - x_j||^2) with a zero diagonal.
    2. Symmetric normalized Laplacian L = I - D^-1/2 W D^-1/2, D = diag of row sums of W.
    3. Take the eigenvectors of the n_clusters smallest eigenvalues of L, normalize each row to length 1.
    4. Run k-means on those rows.
    """
    X = np.asarray(X, float)
    W = np.exp(-gamma * pairwise_sq_dists(X, X))
    np.fill_diagonal(W, 0.0)
    d_inv_sqrt = 1.0 / np.sqrt(W.sum(axis=1))
    L = np.eye(len(X)) - d_inv_sqrt[:, None] * W * d_inv_sqrt[None, :]
    _, vecs = np.linalg.eigh(L)                                   # eigenvalues in ascending order
    U = vecs[:, :n_clusters]
    U = U / np.linalg.norm(U, axis=1, keepdims=True)
    return kmeans(U, n_clusters, n_init=10, seed=seed)[1]
