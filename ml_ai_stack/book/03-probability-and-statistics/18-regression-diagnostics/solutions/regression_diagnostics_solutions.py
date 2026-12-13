"""Reference solutions for the chapter 3.18 exercises.

Exercise 1 (written). h_ii is at most 1 because H is symmetric and idempotent: h_ii = sum_j h_ij^2
>= h_ii^2, so h_ii <= 1. With an intercept column, the projection onto span(1) is inside the column
space of X, which gives h_ii >= 1/n. The trace of H equals the rank p, so the h_ii sum to p.

Exercise 2 (`dffits`). DFFITS_i = t_i * sqrt(h_ii / (1 - h_ii)) measures the change in the
fitted value of case i, in standard errors, when case i is dropped.

Exercise 3 (`loo_residuals`). The leave-one-out (PRESS) residual of case i is e_i / (1 - h_ii): the
prediction error for y_i from a fit that never saw it, without any refitting.

Exercise 4 (`flag_cases`). Combine the rules of thumb into one report.
"""
from __future__ import annotations

import numpy as np


def dffits(d) -> np.ndarray:
    """DFFITS for every case of a `Diagnostics` result."""
    return d.studentized * np.sqrt(d.leverage / (1 - d.leverage))


def loo_residuals(X, y) -> np.ndarray:
    """Leave-one-out prediction errors e_i / (1 - h_ii), without refitting."""
    from regression_diagnostics import diagnostics
    d = diagnostics(X, y)
    return d.resid / (1 - d.leverage)


def flag_cases(d, resid_cut: float = 2.5) -> dict:
    """Indices of outliers (|studentized| > resid_cut), high-leverage cases (h > 2p/n)
    and influential cases (Cook's D > 4/(n - p - 1))."""
    return {"outlier": np.flatnonzero(np.abs(d.studentized) > resid_cut).tolist(),
            "leverage": np.flatnonzero(d.leverage > 2 * d.p / d.n).tolist(),
            "influential": np.flatnonzero(d.cooks > 4 / (d.n - d.p - 1)).tolist()}
