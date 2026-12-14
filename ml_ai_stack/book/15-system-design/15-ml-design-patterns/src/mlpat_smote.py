"""SMOTE from scratch (chapter 15.15, pattern 10: Rebalancing).

For each synthetic point: pick a minority row x, pick one of its k nearest *minority* neighbours x_nn, and
return x + u * (x_nn - x). Chawla et al. (2002) draw one scalar u in [0, 1) per point, which puts the new point
on the line segment between the two parents. Drawing u separately for every feature (u is then a vector,
multiplied element by element) puts it anywhere in the box spanned by the parents.
"""
from __future__ import annotations

import numpy as np


def nearest_minority_neighbors(X_min: np.ndarray, k: int) -> np.ndarray:
    """Indices of each minority row's k nearest other minority rows (Euclidean)."""
    d = ((X_min[:, None, :] - X_min[None, :, :]) ** 2).sum(axis=2)
    np.fill_diagonal(d, np.inf)
    k = min(k, len(X_min) - 1)
    return np.argsort(d, axis=1)[:, :k]


def smote_points(X_min: np.ndarray, n_new: int, k: int = 5, per_feature: bool = True, seed: int = 0):
    """Synthetic minority points. Returns (points, parent index a, parent index b) into X_min."""
    rng = np.random.default_rng(seed)
    nbrs = nearest_minority_neighbors(X_min, k)
    a = rng.integers(0, len(X_min), n_new)
    b = nbrs[a, rng.integers(0, nbrs.shape[1], n_new)]
    u = rng.random((n_new, X_min.shape[1])) if per_feature else rng.random((n_new, 1))
    return X_min[a] + u * (X_min[b] - X_min[a]), a, b


def resample_to_ratio(X, y, target_ratio: float = 1.0, k: int = 5, per_feature: bool = True, seed: int = 0,
                      method: str = "smote"):
    """Add minority rows until n_minority / n_majority reaches target_ratio (1.0 means balanced).

    method 'smote' creates synthetic points; 'random' repeats existing minority rows (random oversampling).
    Returns (X_new, y_new, parents) where parents lists the indices (into the input arrays) of the rows each
    added point was built from; it is empty for the original rows.
    """
    X, y = np.asarray(X, float), np.asarray(y)
    pos = np.flatnonzero(y == 1)
    n_new = max(0, int(round(target_ratio * np.sum(y == 0))) - len(pos))
    if n_new == 0:
        return X, y, np.empty((0, 2), int)
    if method == "random":
        pick = np.random.default_rng(seed).choice(pos, n_new, replace=True)
        return np.vstack([X, X[pick]]), np.r_[y, np.ones(n_new, int)], np.column_stack([pick, pick])
    pts, a, b = smote_points(X[pos], n_new, k, per_feature, seed)
    return np.vstack([X, pts]), np.r_[y, np.ones(n_new, int)], np.column_stack([pos[a], pos[b]])


def cv_scores_with_resampling(make_model, X, y, folds, resample, score):
    """Cross-validate while resampling INSIDE each training fold only.

    folds: list of (train_idx, test_idx). resample(Xtr, ytr, seed) -> (X', y', parents), with parents indexing
    the training arrays. The test fold is never touched. Returns (scores, for each fold the global indices of
    the original rows that synthetic points were built from).
    """
    scores, used = [], []
    for i, (tr, te) in enumerate(folds):
        Xr, yr, parents = resample(X[tr], y[tr], i)
        used.append(np.unique(tr[parents]) if len(parents) else np.array([], int))
        scores.append(score(y[te], make_model().fit(Xr, yr).predict_proba(X[te])[:, 1]))
    return scores, used


def cv_scores_resample_first(make_model, X, y, n_splits, resample, score, seed: int = 0) -> list[float]:
    """The mistake: resample the whole data set first, then split the enlarged set.

    Synthetic points land in test folds while their parents (and their sibling points) sit in the training folds,
    so the test fold is partly a rearrangement of the training data, and the test mix is no longer the real one.
    """
    Xr, yr, _ = resample(X, y, seed)
    order = np.random.default_rng(seed).permutation(len(yr))
    scores = []
    for f in range(n_splits):
        te = order[f::n_splits]
        tr = np.setdiff1d(order, te)
        scores.append(score(yr[te], make_model().fit(Xr[tr], yr[tr]).predict_proba(Xr[te])[:, 1]))
    return scores
