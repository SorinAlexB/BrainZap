"""Bias and variance of cross-validation estimators of test error (chapter 6.7, Step 9)."""
from __future__ import annotations

import numpy as np


def _design(x: np.ndarray, degree: int = 3) -> np.ndarray:
    return np.column_stack([x ** k for k in range(degree + 1)])


def _fit(x, y, degree=3):
    return np.linalg.lstsq(_design(x, degree), y, rcond=None)[0]


def truth(x: np.ndarray) -> np.ndarray:
    return np.sin(2 * np.pi * x) + 0.5 * x


def make_set(n: int, rng: np.random.Generator, noise: float = 0.5):
    x = rng.uniform(0, 1, n)
    return x, truth(x) + rng.normal(0, noise, n)


def validation_estimate(x, y, rng: np.random.Generator, degree: int = 3) -> float:
    """Fit on a random half, score on the other half."""
    perm = rng.permutation(len(y))
    tr, va = perm[: len(y) // 2], perm[len(y) // 2:]
    b = _fit(x[tr], y[tr], degree)
    return float(np.mean((y[va] - _design(x[va], degree) @ b) ** 2))


def kfold_estimate(x, y, k: int, rng: np.random.Generator, degree: int = 3) -> float:
    """k-fold CV estimate of the MSE: the average of the k held-out mean squared errors, weighted by fold size."""
    folds = np.array_split(rng.permutation(len(y)), k)
    sse = 0.0
    for te in folds:
        tr = np.setdiff1d(np.arange(len(y)), te)
        b = _fit(x[tr], y[tr], degree)
        sse += float(np.sum((y[te] - _design(x[te], degree) @ b) ** 2))
    return sse / len(y)


def loocv_estimate(x, y, degree: int = 3) -> float:
    """Leave-one-out MSE from one fit, through the hat-matrix diagonal: mean ((y - yhat) / (1 - h))^2."""
    A = _design(x, degree)
    H = A @ np.linalg.pinv(A)
    resid = y - H @ y
    return float(np.mean((resid / (1 - np.diag(H))) ** 2))


def study(n: int = 100, n_sets: int = 200, n_fresh: int = 100_000, noise: float = 0.5, degree: int = 3,
          seed: int = 0) -> dict:
    """Over n_sets training sets: true test error of the full-data fit (from n_fresh fresh points) and four CV estimates."""
    rng = np.random.default_rng(seed)
    x_new = rng.uniform(0, 1, n_fresh)
    y_new = truth(x_new) + rng.normal(0, noise, n_fresh)
    A_new = _design(x_new, degree)
    out = {k: [] for k in ("true", "validation", "loocv", "5-fold", "10-fold")}
    for _ in range(n_sets):
        x, y = make_set(n, rng, noise)
        b = _fit(x, y, degree)
        out["true"].append(np.mean((y_new - A_new @ b) ** 2))
        out["validation"].append(validation_estimate(x, y, rng, degree))
        out["loocv"].append(loocv_estimate(x, y, degree))
        out["5-fold"].append(kfold_estimate(x, y, 5, rng, degree))
        out["10-fold"].append(kfold_estimate(x, y, 10, rng, degree))
    return {k: np.array(v) for k, v in out.items()}
