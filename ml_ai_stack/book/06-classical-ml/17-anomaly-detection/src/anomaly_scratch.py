"""Anomaly detection from scratch: robust univariate scores, Mahalanobis distance,
isolation forest, local outlier factor, and ranking metrics for rare positives.

Convention everywhere: a HIGHER score means MORE anomalous.
"""
from __future__ import annotations

import numpy as np

EULER_GAMMA = 0.5772156649015329


# ------------------------------------------------------------ univariate scores

def zscore(x: np.ndarray) -> np.ndarray:
    """|x - mean| / std. The mean and std are themselves moved by outliers."""
    x = np.asarray(x, float)
    return np.abs(x - x.mean()) / x.std()


def robust_zscore(x: np.ndarray) -> np.ndarray:
    """|x - median| / (1.4826 MAD): the modified z-score. 1.4826 = 1/Phi^-1(3/4) makes
    the MAD equal the standard deviation for normal data."""
    x = np.asarray(x, float)
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    return np.abs(x - med) / (1.4826 * mad)


def iqr_score(x: np.ndarray) -> np.ndarray:
    """How far x lies outside Tukey's fences [Q1 - 1.5 IQR, Q3 + 1.5 IQR], in IQR units.

    0 inside the fences, so a positive score means "flagged"."""
    x = np.asarray(x, float)
    q1, q3 = np.percentile(x, [25, 75])
    iqr = q3 - q1
    return (np.maximum(q1 - 1.5 * iqr - x, 0.0) + np.maximum(x - q3 - 1.5 * iqr, 0.0)) / iqr


def mahalanobis_scores(X: np.ndarray, mean: np.ndarray | None = None,
                       cov: np.ndarray | None = None) -> np.ndarray:
    """Squared Mahalanobis distance (x - mu)^T S^-1 (x - mu) of every row of X.

    With mean/cov omitted they are estimated from X (a one-class fit on X itself).
    """
    X = np.asarray(X, float)
    mu = X.mean(axis=0) if mean is None else mean
    S = np.cov(X, rowvar=False) if cov is None else cov
    diff = X - mu
    return np.einsum("ij,jk,ik->i", diff, np.linalg.pinv(np.atleast_2d(S)), diff)


# ---------------------------------------------------------------- isolation forest

def average_path_length(n: np.ndarray | float) -> np.ndarray:
    """c(n): expected path length of an unsuccessful search in a binary search tree of n
    points, c(n) = 2 H(n-1) - 2 (n-1)/n with the harmonic number H(i) ~ ln(i) + Euler gamma.
    c(1) = 0, c(2) = 1."""
    n = np.asarray(n, float)
    out = np.zeros_like(n)
    out = np.where(n == 2, 1.0, out)
    big = n > 2
    nb = np.where(big, n, 3.0)
    out = np.where(big, 2.0 * (np.log(nb - 1.0) + EULER_GAMMA) - 2.0 * (nb - 1.0) / nb, out)
    return out


class _Node:
    __slots__ = ("feature", "threshold", "left", "right", "size")

    def __init__(self, size: int, feature: int = -1, threshold: float = 0.0, left=None, right=None):
        self.size, self.feature, self.threshold, self.left, self.right = size, feature, threshold, left, right


def _build(X: np.ndarray, depth: int, max_depth: int, rng: np.random.Generator) -> _Node:
    n = len(X)
    if depth >= max_depth or n <= 1:
        return _Node(n)
    lo, hi = X.min(axis=0), X.max(axis=0)
    candidates = np.flatnonzero(hi > lo)
    if len(candidates) == 0:
        return _Node(n)
    f = int(rng.choice(candidates))
    thr = rng.uniform(lo[f], hi[f])
    mask = X[:, f] < thr
    return _Node(n, f, thr, _build(X[mask], depth + 1, max_depth, rng),
                 _build(X[~mask], depth + 1, max_depth, rng))


def _path_lengths(node: _Node, X: np.ndarray, idx: np.ndarray, depth: int, out: np.ndarray) -> None:
    if node.left is None:
        # An external node with s > 1 points (depth limit hit): add the expected extra depth c(s).
        out[idx] = depth + average_path_length(node.size)
        return
    mask = X[idx, node.feature] < node.threshold
    _path_lengths(node.left, X, idx[mask], depth + 1, out)
    _path_lengths(node.right, X, idx[~mask], depth + 1, out)


class IsolationForest:
    """Isolation forest (Liu, Ting and Zhou 2008).

    Each tree is grown on a random subsample of `max_samples` points by choosing a random
    feature and a uniformly random split value until points are isolated or the depth
    limit ceil(log2(max_samples)) is reached. The anomaly score is
    s(x) = 2 ** (-E[h(x)] / c(max_samples)), close to 1 for anomalies and well below
    0.5 for the densest regions.
    """

    def __init__(self, n_trees: int = 100, max_samples: int = 256, seed: int = 0):
        self.n_trees, self.max_samples, self.seed = n_trees, max_samples, seed

    def fit(self, X) -> "IsolationForest":
        X = np.asarray(X, float)
        rng = np.random.default_rng(self.seed)
        self.psi_ = min(self.max_samples, len(X))
        max_depth = int(np.ceil(np.log2(max(self.psi_, 2))))
        self.trees_ = []
        for _ in range(self.n_trees):
            sub = X[rng.choice(len(X), self.psi_, replace=False)]
            self.trees_.append(_build(sub, 0, max_depth, rng))
        return self

    def mean_path_length(self, X) -> np.ndarray:
        X = np.asarray(X, float)
        total = np.zeros(len(X))
        out = np.zeros(len(X))
        for tree in self.trees_:
            _path_lengths(tree, X, np.arange(len(X)), 0, out)
            total += out
        return total / len(self.trees_)

    def score_samples(self, X) -> np.ndarray:
        """Anomaly score in (0, 1); higher is more anomalous."""
        return 2.0 ** (-self.mean_path_length(X) / float(average_path_length(self.psi_)))


# --------------------------------------------------------------- local outlier factor

class LocalOutlierFactor:
    """Local outlier factor (Breunig, Kriegel, Ng and Sander 2000).

    k-distance(a): distance from a to its k-th nearest neighbour.
    reach-dist_k(a, b) = max(k-distance(b), d(a, b)).
    lrd(a) = 1 / mean over b in N_k(a) of reach-dist_k(a, b)      (local reachability density)
    LOF(a) = mean over b in N_k(a) of lrd(b) / lrd(a)
    A value near 1 means a has the same density as its neighbours; clearly above 1 means a
    sits in a sparser area than its neighbours.
    """

    def __init__(self, n_neighbors: int = 20):
        self.n_neighbors = n_neighbors

    @staticmethod
    def _dist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        d2 = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
        return np.sqrt(np.maximum(d2, 0.0))

    def fit(self, X) -> "LocalOutlierFactor":
        X = np.asarray(X, float)
        k = self.n_neighbors
        if not 1 <= k < len(X):
            raise ValueError("need 1 <= n_neighbors < n_samples")
        self.X_ = X
        D = self._dist(X, X)
        np.fill_diagonal(D, np.inf)                     # a point is not its own neighbour
        self.nbr_ = np.argsort(D, axis=1)[:, :k]
        self.nbr_dist_ = np.take_along_axis(D, self.nbr_, axis=1)
        self.k_distance_ = self.nbr_dist_[:, -1]
        reach = np.maximum(self.nbr_dist_, self.k_distance_[self.nbr_])
        self.lrd_ = 1.0 / (reach.mean(axis=1) + 1e-10)
        self.lof_ = self.lrd_[self.nbr_].mean(axis=1) / self.lrd_
        return self

    def score_new(self, Xq) -> np.ndarray:
        """LOF of new points with respect to the fitted data (novelty detection)."""
        Xq = np.asarray(Xq, float)
        k = self.n_neighbors
        D = self._dist(Xq, self.X_)
        nbr = np.argsort(D, axis=1)[:, :k]
        d = np.take_along_axis(D, nbr, axis=1)
        reach = np.maximum(d, self.k_distance_[nbr])
        lrd_q = 1.0 / (reach.mean(axis=1) + 1e-10)
        return self.lrd_[nbr].mean(axis=1) / lrd_q


# --------------------------------------------------------------------- evaluation

def roc_auc(y_true: np.ndarray, score: np.ndarray) -> float:
    """Probability that a random anomaly scores above a random normal point (ties count 1/2)."""
    y = np.asarray(y_true).astype(bool)
    s = np.asarray(score, float)
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    n_pos, n_neg = y.sum(), (~y).sum()
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def precision_recall_points(y_true: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(precision, recall) after each distinct score threshold, from the highest score down."""
    y = np.asarray(y_true).astype(bool)
    s = np.asarray(score, float)
    order = np.argsort(-s, kind="mergesort")
    ys, ss = y[order], s[order]
    tp = np.cumsum(ys)
    last = np.r_[ss[1:] != ss[:-1], True]               # last index of each tied group
    tp = tp[last]
    predicted = (np.arange(len(ys)) + 1)[last]
    return tp / predicted, tp / y.sum()


def average_precision(y_true: np.ndarray, score: np.ndarray) -> float:
    """AP = sum_n (R_n - R_{n-1}) P_n, the step-wise area under the precision-recall curve."""
    p, r = precision_recall_points(y_true, score)
    return float(np.sum(np.diff(np.r_[0.0, r]) * p))


def precision_at_k(y_true: np.ndarray, score: np.ndarray, k: int) -> float:
    """Fraction of anomalies among the k highest-scoring points."""
    top = np.argsort(-np.asarray(score, float), kind="mergesort")[:k]
    return float(np.asarray(y_true).astype(bool)[top].mean())


def make_two_density_data(seed: int = 0, n_dense: int = 300, n_sparse: int = 300,
                          n_local: int = 10, n_global: int = 10):
    """2D toy data: a dense cluster (sd 0.5) at the origin, a sparse cluster (sd 2.0) at (8, 8),
    `n_local` anomalies ringing the dense cluster at radius about 3 (normal in the sparse
    cluster's scale but isolated in the dense one) and `n_global` anomalies spread widely.
    Returns (X, y) with y = 1 for anomalies."""
    rng = np.random.default_rng(seed)
    dense = rng.normal(0.0, 0.5, (n_dense, 2))
    sparse = rng.normal(8.0, 2.0, (n_sparse, 2))
    ang = rng.uniform(0, 2 * np.pi, n_local)
    local = np.c_[3.0 * np.cos(ang), 3.0 * np.sin(ang)] + rng.normal(0, 0.15, (n_local, 2))
    glob = rng.uniform(-6, 14, (n_global, 2))
    X = np.vstack([dense, sparse, local, glob])
    y = np.r_[np.zeros(n_dense + n_sparse), np.ones(n_local + n_global)].astype(int)
    return X, y
