"""Design matrices with interactions and main effects (chapter 3.12 extension)."""
from __future__ import annotations

import numpy as np


def interaction_design(x1, x2, center: bool = False) -> np.ndarray:
    """Columns [1, x1, x2, x1*x2]; with center=True the predictors are mean-centred first."""
    x1, x2 = np.asarray(x1, float), np.asarray(x2, float)
    if center:
        x1, x2 = x1 - x1.mean(), x2 - x2.mean()
    return np.column_stack([np.ones(len(x1)), x1, x2, x1 * x2])


def factor_by_numeric_design(x, g) -> tuple[np.ndarray, list[str]]:
    """Columns for y ~ x * C(g) with treatment coding (first sorted level is the baseline).

    Returns the matrix and the column names: 1, x, g[level], x:g[level] for every non-baseline level.
    """
    x, g = np.asarray(x, float), np.asarray(g)
    levels = sorted(set(g.tolist()))
    cols, names = [np.ones(len(x)), x], ["1", "x"]
    for lev in levels[1:]:
        d = (g == lev).astype(float)
        cols += [d, d * x]
        names += [f"g[{lev}]", f"x:g[{lev}]"]
    return np.column_stack(cols), names


def group_slopes(coef, names: list[str]) -> dict:
    """Per-group slope of x from a factor-by-numeric fit: baseline slope plus each interaction term."""
    out = {"baseline": float(coef[names.index("x")])}
    for i, nm in enumerate(names):
        if nm.startswith("x:g["):
            out[nm[4:-1]] = float(coef[names.index("x")] + coef[i])
    return out
