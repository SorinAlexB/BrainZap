"""Feature selection and what each kept feature costs (chapter 5.5, step 9).

Filter selection ranks columns by a score computed one column at a time; model-based selection ranks them by what a
quick model uses. Either way the choice is learned from labels, so it must be learned inside each training fold.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold, StratifiedKFold


def abs_correlation(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """|Pearson correlation| of every column with the target (a filter score; sees only straight-line links)."""
    Xc = X - X.mean(axis=0)
    yc = y - y.mean()
    denom = np.sqrt((Xc ** 2).sum(axis=0) * (yc ** 2).sum())
    return np.abs(Xc.T @ yc) / np.where(denom == 0, 1.0, denom)


def forest_importance(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Model-based score: the impurity importance of every column in a quick random forest (it can use interactions)."""
    return RandomForestClassifier(100, min_samples_leaf=5, random_state=0, n_jobs=1).fit(X, y).feature_importances_


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k highest scores, sorted by column index; ties break toward the lower index."""
    order = np.argsort(-scores, kind="stable")[:k]
    return np.sort(order)


def knee(ks: list[int], values: list[float], tolerance: float) -> int:
    """The smallest k whose value is within `tolerance` of the best value: the cheapest set that is good enough."""
    best = max(values)
    for k, v in zip(ks, values):
        if v >= best - tolerance:
            return k
    return ks[-1]


def cv_accuracy(model, X, y, k: int, scorer=abs_correlation, inside: bool = True, folds: int = 5, seed: int = 0) -> float:
    """Cross-validated accuracy of `model` on the k best columns.

    inside=True learns the ranking from each training fold only (correct). inside=False ranks the columns once on
    ALL rows, then cross-validates: the held-out rows already helped to choose the columns, so the score is inflated.
    """
    cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
    cols_all = top_k(scorer(X, y), k)
    accs = []
    for tr, te in cv.split(X, y):
        cols = top_k(scorer(X[tr], y[tr]), k) if inside else cols_all
        m = clone(model).fit(X[tr][:, cols], y[tr])
        accs.append(m.score(X[te][:, cols], y[te]))
    return float(np.mean(accs))


def churn(model, X, y, X_test, cols, n_pairs: int = 6, seed: int = 0) -> float:
    """Mean share of test predictions that flip between two models trained on bootstrap resamples (see 14.9)."""
    rng = np.random.default_rng(seed)
    flips = []
    for _ in range(n_pairs):
        preds = []
        for _ in range(2):
            idx = rng.integers(0, len(y), len(y))
            preds.append(clone(model).fit(X[idx][:, cols], y[idx]).predict(X_test[:, cols]))
        flips.append(np.mean(preds[0] != preds[1]))
    return float(np.mean(flips))

