"""k-nearest neighbors from scratch (Fix and Hodges 1951, Cover and Hart 1967).

Brute-force neighbor search with Minkowski distances, a classifier (majority
or distance-weighted vote) and a regressor (mean of the neighbors' targets),
a small k-d tree for exact nearest-neighbor search, and a helper that shows
how distances concentrate in high dimensions.

Conventions follow scikit-learn's KNeighborsClassifier/Regressor so the two
can be compared: ties in the vote go to the smallest class label, and with
weights="distance" a query that coincides with training points gets the
average of those points only.
"""
from __future__ import annotations

import heapq

import numpy as np


def pairwise_distances(A: np.ndarray, B: np.ndarray, p: float = 2) -> np.ndarray:
    """Minkowski distances (sum_j |a_j - b_j|^p)^(1/p) between every row of A and every row of B.

    p=2 is Euclidean, p=1 Manhattan, p=np.inf Chebyshev (largest coordinate gap).
    """
    A = np.atleast_2d(np.asarray(A, dtype=float))
    B = np.atleast_2d(np.asarray(B, dtype=float))
    if p == 2:
        # ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b : one matrix product instead of a 3-D array
        sq = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2.0 * A @ B.T
        return np.sqrt(np.maximum(sq, 0.0))
    diff = np.abs(A[:, None, :] - B[None, :, :])
    if np.isinf(p):
        return diff.max(axis=2)
    return (diff ** p).sum(axis=2) ** (1.0 / p)


def kneighbors(X_train: np.ndarray, X_query: np.ndarray, k: int, p: float = 2):
    """Distances and indices of the k nearest training rows for every query row.

    Returns (dist, idx), both of shape (n_query, k), sorted from nearest to
    farthest. Equal distances are broken by the lower training index.
    """
    n = len(X_train)
    if not 1 <= k <= n:
        raise ValueError(f"k must be between 1 and {n}, got {k}")
    D = pairwise_distances(X_query, X_train, p)
    idx = np.argsort(D, axis=1, kind="stable")[:, :k]
    return np.take_along_axis(D, idx, axis=1), idx


def neighbor_weights(dist: np.ndarray, weights: str) -> np.ndarray:
    """Vote weights for each neighbor: all 1 ("uniform") or 1/distance ("distance").

    With "distance", a query at distance 0 from some neighbors gives weight 1
    to those neighbors and 0 to the rest (the 1/0 limit), as scikit-learn does.
    """
    if weights == "uniform":
        return np.ones_like(dist)
    if weights != "distance":
        raise ValueError("weights must be 'uniform' or 'distance'")
    zero = dist == 0
    with np.errstate(divide="ignore"):
        w = 1.0 / dist
    rows = zero.any(axis=1)
    w[rows] = zero[rows].astype(float)
    return w


class KNNClassifier:
    """k-NN classifier: predict_proba is the (weighted) share of each class
    among the k nearest training points, predict its argmax."""

    def __init__(self, k: int = 5, weights: str = "uniform", p: float = 2):
        self.k, self.weights, self.p = k, weights, p

    def fit(self, X, y) -> "KNNClassifier":
        # "Training" only stores the data: all the work happens at prediction time.
        self.X_ = np.asarray(X, dtype=float)
        self.classes_, self.y_ = np.unique(np.asarray(y), return_inverse=True)
        return self

    def predict_proba(self, X) -> np.ndarray:
        dist, idx = kneighbors(self.X_, X, self.k, self.p)
        w = neighbor_weights(dist, self.weights)
        K = len(self.classes_)
        votes = np.zeros((len(idx), K))
        for c in range(K):
            votes[:, c] = (w * (self.y_[idx] == c)).sum(axis=1)
        return votes / votes.sum(axis=1, keepdims=True)

    def predict(self, X) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class KNNRegressor:
    """k-NN regressor: the (weighted) mean target of the k nearest training points."""

    def __init__(self, k: int = 5, weights: str = "uniform", p: float = 2):
        self.k, self.weights, self.p = k, weights, p

    def fit(self, X, y) -> "KNNRegressor":
        self.X_ = np.asarray(X, dtype=float)
        self.y_ = np.asarray(y, dtype=float)
        return self

    def predict(self, X) -> np.ndarray:
        dist, idx = kneighbors(self.X_, X, self.k, self.p)
        w = neighbor_weights(dist, self.weights)
        return (w * self.y_[idx]).sum(axis=1) / w.sum(axis=1)


# ---- k-d tree ---------------------------------------------------------------

class KDTree:
    """Exact Euclidean k-nearest-neighbor search with a k-d tree (Bentley 1975).

    Each internal node splits its points at the median of the coordinate with
    the largest spread; leaves hold at most `leaf_size` points. A query visits
    the side containing it first and skips the other side when the splitting
    plane is farther away than the current k-th best distance.
    `n_distance_evals` counts point-to-point distances computed by the last query.
    """

    def __init__(self, X: np.ndarray, leaf_size: int = 10):
        self.X = np.asarray(X, dtype=float)
        self.leaf_size = leaf_size
        self.root = self._build(np.arange(len(self.X)))

    def _build(self, idx: np.ndarray):
        if len(idx) <= self.leaf_size:
            return ("leaf", idx)
        pts = self.X[idx]
        dim = int(np.argmax(pts.max(axis=0) - pts.min(axis=0)))
        order = idx[np.argsort(pts[:, dim], kind="stable")]
        mid = len(order) // 2
        split = float(self.X[order[mid], dim])
        return ("node", dim, split, self._build(order[:mid]), self._build(order[mid:]))

    def query(self, x: np.ndarray, k: int = 1):
        """(distances, indices) of the k nearest points to the single point x, nearest first."""
        x = np.asarray(x, dtype=float)
        heap: list[tuple[float, int]] = []   # max-heap via negated distances, size <= k
        self.n_distance_evals = 0

        def visit(node) -> None:
            if node[0] == "leaf":
                idx = node[1]
                d = np.sqrt(((self.X[idx] - x) ** 2).sum(axis=1))
                self.n_distance_evals += len(idx)
                for di, i in zip(d, idx):
                    item = (-float(di), -int(i))   # on equal distance, keep the lower index
                    if len(heap) < k:
                        heapq.heappush(heap, item)
                    elif item > heap[0]:
                        heapq.heapreplace(heap, item)
                return
            _, dim, split, left, right = node
            gap = x[dim] - split
            near, far = (left, right) if gap < 0 else (right, left)
            visit(near)
            if len(heap) < k or abs(gap) <= -heap[0][0]:
                visit(far)

        visit(self.root)
        best = sorted((-d, -i) for d, i in heap)
        return np.array([b[0] for b in best]), np.array([b[1] for b in best])


# ---- curse of dimensionality ------------------------------------------------

def distance_contrast(n: int, d: int, rng: np.random.Generator) -> float:
    """For one random query and n random points in the unit cube [0, 1]^d,
    (farthest - nearest) / nearest Euclidean distance. It shrinks toward 0 as d grows."""
    X = rng.uniform(size=(n, d))
    q = rng.uniform(size=d)
    dist = np.sqrt(((X - q) ** 2).sum(axis=1))
    return float((dist.max() - dist.min()) / dist.min())


def edge_length_for_fraction(r: float, d: int) -> float:
    """Edge of the sub-cube of [0, 1]^d that holds a fraction r of uniform data: r^(1/d)."""
    return r ** (1.0 / d)
