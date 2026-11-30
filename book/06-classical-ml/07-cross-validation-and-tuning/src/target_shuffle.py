"""Vast-search bias and target shuffling (chapter 6.7).

A fast linear classifier (least squares on a +1/-1 label) keeps the repeated searches cheap enough
to run inside a shuffle loop.
"""
from __future__ import annotations

import numpy as np


def random_subsets(n_features: int, size: int, n_candidates: int, seed: int) -> list[tuple[int, ...]]:
    rng = np.random.default_rng(seed)
    return [tuple(sorted(rng.choice(n_features, size, replace=False).tolist())) for _ in range(n_candidates)]


def fold_ids(n: int, k: int, seed: int) -> np.ndarray:
    """Random fold label 0..k-1 for each row, as equal as possible."""
    return np.random.default_rng(seed).permutation(np.arange(n) % k)


def cv_accuracy(X, y, cols, folds: np.ndarray) -> float:
    """Cross-validated accuracy of a least-squares classifier that uses only `cols`."""
    Xc = np.column_stack([np.ones(len(y)), np.asarray(X)[:, list(cols)]])
    t = 2.0 * np.asarray(y) - 1.0
    hits = 0
    for f in np.unique(folds):
        te = folds == f
        beta, *_ = np.linalg.lstsq(Xc[~te], t[~te], rcond=None)
        hits += int(np.sum((Xc[te] @ beta > 0) == (t[te] > 0)))
    return hits / len(y)


def best_of(X, y, subsets, folds: np.ndarray) -> tuple[float, tuple[int, ...], np.ndarray]:
    """(best CV accuracy, its columns, all candidate scores)."""
    scores = np.array([cv_accuracy(X, y, c, folds) for c in subsets])
    i = int(np.argmax(scores))
    return float(scores[i]), subsets[i], scores


def shuffle_null(X, y, subsets, folds: np.ndarray, n_shuffles: int, seed: int) -> np.ndarray:
    """Best-of-search score after permuting y, repeated: the null distribution of the *whole search*."""
    rng = np.random.default_rng(seed)
    return np.array([best_of(X, rng.permutation(y), subsets, folds)[0] for _ in range(n_shuffles)])


def empirical_p(observed: float, null: np.ndarray) -> float:
    """(1 + number of null scores at least as large) / (1 + number of shuffles)."""
    return float((1 + np.sum(np.asarray(null) >= observed)) / (1 + len(null)))
