"""Matrix completion by iterative low-rank SVD (the "hard impute" algorithm).

Fill the missing cells with column means, then alternate: take the best rank-M approximation of the
completed matrix, and copy it into the missing cells only. Observed cells are never changed.
"""
from __future__ import annotations

import numpy as np


def low_rank_approx(A: np.ndarray, rank: int) -> np.ndarray:
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    return (U[:, :rank] * s[:rank]) @ Vt[:rank]


def mean_impute(X: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """Replace each missing cell (observed == False) by the mean of the observed cells in its column."""
    filled = np.where(observed, X, 0.0)
    col_mean = filled.sum(axis=0) / observed.sum(axis=0)
    return np.where(observed, X, col_mean)


def iterative_svd_impute(X: np.ndarray, observed: np.ndarray, rank: int, n_iter: int = 200, tol: float = 1e-10):
    """Returns (completed matrix, history of the mean squared error on the observed cells).

    The history is non-increasing: each step minimizes the objective over the missing cells (the
    copy-in step) and then over the rank-M matrix (the SVD step). It stops when the history stops moving.
    """
    A = mean_impute(X, observed)
    history = []
    for _ in range(n_iter):
        L = low_rank_approx(A, rank)
        history.append(float(np.mean((X[observed] - L[observed]) ** 2)))
        A = np.where(observed, X, L)                   # observed cells stay exactly as given
        if len(history) > 1 and history[-2] - history[-1] < tol:
            break
    return A, history


def column_mean_imputation_rmse(X, observed, truth):
    return float(np.sqrt(np.mean((mean_impute(X, observed)[~observed] - truth[~observed]) ** 2)))


def choose_rank(X: np.ndarray, observed: np.ndarray, ranks, n_hide: int, n_rep: int, rng: np.random.Generator,
                n_iter: int = 100) -> dict:
    """Pick the rank by hiding extra observed cells, completing, and scoring on the hidden ones.

    Returns {rank: mean RMSE over the repetitions}.
    """
    cells = np.flatnonzero(observed)
    errors = {m: [] for m in ranks}
    for _ in range(n_rep):
        hide = rng.choice(cells, n_hide, replace=False)
        obs2 = observed.copy()
        obs2.flat[hide] = False
        for m in ranks:
            A, _ = iterative_svd_impute(X, obs2, m, n_iter=n_iter)
            errors[m].append(np.sqrt(np.mean((A.flat[hide] - X.flat[hide]) ** 2)))
    return {m: float(np.mean(v)) for m, v in errors.items()}
