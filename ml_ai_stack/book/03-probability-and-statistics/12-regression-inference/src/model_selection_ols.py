"""Information criteria and stepwise / all-subsets search for Gaussian linear models (chapter 3.12 extension)."""
from __future__ import annotations

from itertools import combinations
from typing import Callable

import numpy as np


def _rss_and_p(X: np.ndarray, y: np.ndarray, cols: list[int]) -> tuple[float, int]:
    """RSS of an OLS fit on an intercept plus the chosen columns, and the parameter count."""
    A = np.column_stack([np.ones(len(y))] + [X[:, j] for j in cols])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = y - A @ beta
    return float(r @ r), A.shape[1]


def aic_ols(rss: float, n: int, p: int) -> float:
    """AIC = n ln(RSS/n) + 2p, dropping the constant n(ln 2 pi + 1). p counts the intercept."""
    return n * np.log(rss / n) + 2 * p


def aicc_ols(rss: float, n: int, p: int) -> float:
    """Small-sample corrected AIC: AIC + 2p(p + 1)/(n - p - 1)."""
    return aic_ols(rss, n, p) + 2 * p * (p + 1) / (n - p - 1)


def bic_ols(rss: float, n: int, p: int) -> float:
    """BIC = n ln(RSS/n) + p ln n."""
    return n * np.log(rss / n) + p * np.log(n)


def cp_ols(rss: float, n: int, p: int, sigma2_full: float) -> float:
    """Mallows' Cp = RSS / sigma2_full - n + 2p; about p for a model with no bias."""
    return rss / sigma2_full - n + 2 * p


def criterion_value(X, y, cols: list[int], criterion: str = "bic") -> float:
    """Evaluate "aic", "aicc" or "bic" for the model with the given columns."""
    rss, p = _rss_and_p(X, y, cols)
    n = len(y)
    return {"aic": aic_ols, "aicc": aicc_ols, "bic": bic_ols}[criterion](rss, n, p)


def forward_stepwise(X, y, criterion: str = "bic") -> tuple[list[int], list[float]]:
    """Greedy forward selection: add the column that lowers the criterion most, stop when none does."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    chosen: list[int] = []
    best = criterion_value(X, y, chosen, criterion)
    path = [best]
    while True:
        cands = [(criterion_value(X, y, chosen + [j], criterion), j) for j in range(X.shape[1]) if j not in chosen]
        if not cands:
            break
        score, j = min(cands)
        if score >= best - 1e-12:
            break
        chosen.append(j)
        best = score
        path.append(best)
    return chosen, path


def backward_stepwise(X, y, criterion: str = "bic") -> list[int]:
    """Greedy backward elimination from the full model."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    chosen = list(range(X.shape[1]))
    best = criterion_value(X, y, chosen, criterion)
    while chosen:
        cands = [(criterion_value(X, y, [c for c in chosen if c != j], criterion), j) for j in chosen]
        score, j = min(cands)
        if score >= best - 1e-12:
            break
        chosen.remove(j)
        best = score
    return sorted(chosen)


def all_subsets(X, y, criterion: str = "bic", max_size: int | None = None) -> tuple[list[int], float, int]:
    """Exhaustive search over all 2^p column subsets. Returns (best columns, score, models tried)."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    p = X.shape[1]
    best_cols, best, tried = [], criterion_value(X, y, [], criterion), 1
    for size in range(1, (max_size or p) + 1):
        for cols in combinations(range(p), size):
            tried += 1
            score = criterion_value(X, y, list(cols), criterion)
            if score < best:
                best_cols, best = list(cols), score
    return best_cols, best, tried
