"""Weighted least squares from scratch (chapter 6.2 extension)."""
from __future__ import annotations

import numpy as np


def fit_wls(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """beta = (X'WX)^-1 X'Wy, solved without forming an inverse. X includes the intercept column."""
    X, y, w = np.asarray(X, float), np.asarray(y, float), np.asarray(w, float)
    XtW = X.T * w
    return np.linalg.solve(XtW @ X, XtW @ y)


def fit_wls_rowscale(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Same answer by scaling every row by sqrt(w_i) and running ordinary least squares."""
    s = np.sqrt(np.asarray(w, float))
    beta, *_ = np.linalg.lstsq(np.asarray(X, float) * s[:, None], np.asarray(y, float) * s, rcond=None)
    return beta


def expand_by_frequency(X: np.ndarray, y: np.ndarray, counts: np.ndarray):
    """Repeat row i counts[i] times (the unaggregated data that frequency weights summarise)."""
    counts = np.asarray(counts, int)
    return np.repeat(X, counts, axis=0), np.repeat(y, counts)
