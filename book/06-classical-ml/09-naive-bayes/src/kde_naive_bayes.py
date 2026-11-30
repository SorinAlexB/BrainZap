"""Naive Bayes with kernel-density class-conditional densities (chapter 6.9, Step 7)."""
from __future__ import annotations

import numpy as np

from naive_bayes_scratch import logsumexp


def silverman_bandwidth(x: np.ndarray) -> float:
    """Silverman's rule of thumb 0.9 * min(sd, IQR / 1.34) * n^(-1/5) for a Gaussian kernel."""
    x = np.asarray(x, dtype=float)
    sd = x.std(ddof=1)
    iqr = np.subtract(*np.percentile(x, [75, 25]))
    spread = min(sd, iqr / 1.34) if iqr > 0 else sd
    return float(0.9 * spread * len(x) ** (-0.2))


def log_kde(x_query: np.ndarray, data: np.ndarray, h: float) -> np.ndarray:
    """log of the Gaussian-kernel density estimate (1/n) sum_i N(x; data_i, h^2) at each query point (stable)."""
    z = (np.asarray(x_query, dtype=float)[:, None] - np.asarray(data, dtype=float)[None, :]) / h
    return logsumexp(-0.5 * z ** 2 - np.log(h * np.sqrt(2 * np.pi)), axis=1) - np.log(len(data))


class KDENaiveBayes:
    """Naive Bayes whose per-class, per-feature density is a Gaussian kernel density estimate.

    Same decision rule as Gaussian naive Bayes: argmax_c log P(c) + sum_j log p(x_j | c), but with a
    flexible one-dimensional density in place of a normal. `bandwidth_scale` multiplies Silverman's bandwidth.
    """

    def __init__(self, bandwidth_scale: float = 1.0):
        self.bandwidth_scale = bandwidth_scale

    def fit(self, X, y) -> "KDENaiveBayes":
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        self.class_log_prior_ = np.log(np.bincount(y_idx) / len(y))
        self.data_ = [X[y_idx == c] for c in range(len(self.classes_))]
        self.bw_ = np.array([[silverman_bandwidth(D[:, j]) * self.bandwidth_scale for j in range(X.shape[1])]
                             for D in self.data_])
        return self

    def joint_log_likelihood(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        out = np.tile(self.class_log_prior_, (len(X), 1))
        for c, D in enumerate(self.data_):
            for j in range(X.shape[1]):
                out[:, c] += log_kde(X[:, j], D[:, j], self.bw_[c, j])
        return out

    def predict_proba(self, X) -> np.ndarray:
        jll = self.joint_log_likelihood(X)
        return np.exp(jll - logsumexp(jll, axis=1)[:, None])

    def predict(self, X) -> np.ndarray:
        return self.classes_[np.argmax(self.joint_log_likelihood(X), axis=1)]


def bimodal_problem(n: int, seed: int, bimodal: bool = True):
    """Two classes, 3 features.

    Feature 0: class 0 is N(0, 1.2^2); class 1 is two bumps at -1.5 and +1.5 with sd 0.45 (bimodal=True; same mean,
    nearly the same variance), or N(1.2, 1.2^2) (bimodal=False, a plain Gaussian problem). Features 1 and 2 are weak
    Gaussian features with a mean shift of 0.4 between the classes.
    """
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    if bimodal:
        f1 = rng.choice([-1.5, 1.5], n) + rng.normal(0, 0.45, n)
    else:
        f1 = rng.normal(1.2, 1.2, n)
    f0 = np.where(y == 0, rng.normal(0, 1.2, n), f1)
    f12 = rng.normal(0.4 * y[:, None], 1.0, (n, 2))
    return np.column_stack([f0, f12]), y
