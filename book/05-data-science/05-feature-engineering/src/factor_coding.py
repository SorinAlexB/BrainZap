"""Treatment, sum and polynomial coding of factors; consolidating many levels (chapter 5.5 extension)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def treatment_coding(x, baseline=None) -> tuple[np.ndarray, list]:
    """Intercept plus one 0/1 column per non-baseline level. Returns (matrix, column levels).

    Each coefficient is the difference between that level and the baseline (reference) level.
    """
    x = pd.Series(x).reset_index(drop=True)
    levels = sorted(x.unique(), key=str)
    baseline = levels[0] if baseline is None else baseline
    others = [lev for lev in levels if lev != baseline]
    cols = [np.ones(len(x))] + [(x == lev).to_numpy(float) for lev in others]
    return np.column_stack(cols), others


def sum_coding(x) -> tuple[np.ndarray, list]:
    """Intercept plus k - 1 columns that are +1 for the level, -1 for the last level, 0 otherwise.

    Each coefficient is the difference between that level and the unweighted mean of the level means;
    the last level's effect is minus the sum of the others.
    """
    x = pd.Series(x).reset_index(drop=True)
    levels = sorted(x.unique(), key=str)
    last = levels[-1]
    cols = [np.ones(len(x))]
    for lev in levels[:-1]:
        col = (x == lev).to_numpy(float) - (x == last).to_numpy(float)
        cols.append(col)
    return np.column_stack(cols), levels[:-1]


def poly_contrasts(k: int) -> np.ndarray:
    """Orthonormal polynomial contrasts (linear, quadratic, ...) for k equally spaced ordered levels.

    Returns a k x (k - 1) matrix; the columns are orthogonal to each other and to the constant.
    """
    t = np.arange(k, dtype=float) - (k - 1) / 2
    V = np.vander(t, k, increasing=True)
    Q, R = np.linalg.qr(V)
    Q = Q * np.sign(np.diag(R))          # make the diagonal of R positive: leading coefficient > 0
    return Q[:, 1:]


def poly_coding(codes, k: int) -> np.ndarray:
    """Intercept plus the polynomial contrast columns for integer level codes 0..k-1."""
    C = poly_contrasts(k)
    return np.column_stack([np.ones(len(codes)), C[np.asarray(codes, int)]])


def consolidate_levels(levels, residuals, n_groups: int = 5) -> dict:
    """Group the levels of a factor by the median residual of a model fitted without it.

    Levels are ranked by median residual and cut into `n_groups` groups of (nearly) equal numbers of levels.
    Returns {level: group id}, where group 0 holds the most negative residuals.
    """
    s = pd.DataFrame({"lev": pd.Series(levels).to_numpy(), "res": np.asarray(residuals, float)})
    med = s.groupby("lev")["res"].median().sort_values()
    grp = pd.qcut(med.rank(method="first"), n_groups, labels=False)
    return {lev: int(g) for lev, g in grp.items()}
