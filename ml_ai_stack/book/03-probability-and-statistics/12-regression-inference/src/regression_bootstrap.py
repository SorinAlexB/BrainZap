"""Bootstrap intervals for regression coefficients and predictions (chapter 3.12 extension)."""
from __future__ import annotations

import numpy as np


def _fit(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta


def bootstrap_coef_ci(X, y, n_boot: int = 2000, level: float = 0.95, seed: int = 0):
    """Case-resampling bootstrap: refit on rows drawn with replacement. Returns (boot coefs, low, high)."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    n = len(y)
    coefs = np.empty((n_boot, X.shape[1]))
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        coefs[b] = _fit(X[idx], y[idx])
    a = (1 - level) / 2
    return coefs, np.quantile(coefs, a, axis=0), np.quantile(coefs, 1 - a, axis=0)


def bootstrap_prediction_interval(X, y, x0, n_boot: int = 2000, level: float = 0.95, seed: int = 0):
    """Bootstrap prediction interval at x0.

    Each round resamples the cases, refits, predicts at x0 and adds a residual drawn at random
    from the original fit's residuals, so both parameter and noise uncertainty enter.
    """
    X, y, x0 = np.asarray(X, float), np.asarray(y, float), np.asarray(x0, float)
    rng = np.random.default_rng(seed)
    n = len(y)
    resid = y - X @ _fit(X, y)
    preds = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        preds[b] = x0 @ _fit(X[idx], y[idx]) + rng.choice(resid)
    a = (1 - level) / 2
    return float(np.quantile(preds, a)), float(np.quantile(preds, 1 - a))


def bootstrap_prediction_interval_local(X, y, x0, col: int = 1, k: int = 30, n_boot: int = 2000,
                                        level: float = 0.95, seed: int = 0):
    """Like `bootstrap_prediction_interval`, but the added residual comes from the k cases whose
    feature `col` is closest to x0[col]. This lets the noise level change with x (heteroskedasticity)."""
    X, y, x0 = np.asarray(X, float), np.asarray(y, float), np.asarray(x0, float)
    rng = np.random.default_rng(seed)
    n = len(y)
    resid = y - X @ _fit(X, y)
    near = np.argsort(np.abs(X[:, col] - x0[col]))[:k]
    preds = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        preds[b] = x0 @ _fit(X[idx], y[idx]) + rng.choice(resid[near])
    a = (1 - level) / 2
    return float(np.quantile(preds, a)), float(np.quantile(preds, 1 - a))
