"""Nested-model F-test and polynomial degree selection (chapter 3.12, Step 9)."""
from __future__ import annotations

import numpy as np
from scipy import stats


def _rss(X: np.ndarray, y: np.ndarray) -> float:
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    r = y - X @ beta
    return float(r @ r)


def nested_f_test(X_small, X_big, y) -> tuple[float, int, int, float]:
    """F-test that the extra columns of X_big (beyond X_small) all have coefficient 0.

    X_small must be a sub-model of X_big (its columns span a subspace of X_big's).
    Returns (F, df1, df2, p) with df1 = number of extra columns and df2 = n - columns(X_big).
    """
    X0, X1, y = (np.asarray(a, dtype=float) for a in (X_small, X_big, y))
    n, p0, p1 = len(y), X0.shape[1], X1.shape[1]
    if p1 <= p0 or n <= p1:
        raise ValueError("need X_big to have more columns than X_small and n > columns of X_big")
    rss0, rss1 = _rss(X0, y), _rss(X1, y)
    df1, df2 = p1 - p0, n - p1
    F = ((rss0 - rss1) / df1) / (rss1 / df2)
    return float(F), int(df1), int(df2), float(stats.f.sf(F, df1, df2))


def poly_design(x, degree: int) -> np.ndarray:
    """Columns 1, x, ..., x^degree (x is standardized first for numerical stability)."""
    x = np.asarray(x, dtype=float)
    z = (x - x.mean()) / x.std()
    return np.column_stack([z ** k for k in range(degree + 1)])


def sequential_poly_tests(x, y, max_degree: int = 5) -> list[tuple[int, float, float]]:
    """Nested F-tests of degree d against degree d - 1; returns (d, F, p) for d = 1 .. max_degree."""
    out = []
    for d in range(1, max_degree + 1):
        F, _, _, p = nested_f_test(poly_design(x, d - 1), poly_design(x, d), y)
        out.append((d, F, p))
    return out


def null_rejection_rates(n: int = 500, p: int = 100, reps: int = 2_000, alpha: float = 0.05,
                         seed: int = 0) -> tuple[float, float]:
    """Pure-noise regression: (mean number of 'significant' t-tests per fit, share of fits where the F-test rejects)."""
    rng = np.random.default_rng(seed)
    crit_t = stats.t.ppf(1 - alpha / 2, n - p - 1)
    n_sig, f_rej = 0.0, 0
    for _ in range(reps):
        X = np.column_stack([np.ones(n), rng.normal(size=(n, p))])
        y = rng.normal(size=n)
        XtX_inv = np.linalg.inv(X.T @ X)
        beta = XtX_inv @ X.T @ y
        r = y - X @ beta
        s2 = (r @ r) / (n - p - 1)
        t = beta[1:] / np.sqrt(s2 * np.diag(XtX_inv)[1:])
        n_sig += np.sum(np.abs(t) > crit_t)
        rss0 = float(((y - y.mean()) ** 2).sum())
        F = ((rss0 - r @ r) / p) / (r @ r / (n - p - 1))
        f_rej += stats.f.sf(F, p, n - p - 1) < alpha
    return n_sig / reps, f_rej / reps
