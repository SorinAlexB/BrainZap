"""Ordinary least squares with standard errors, tests and intervals (chapter 3.12)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class OLSResult:
    coef: np.ndarray        # beta_hat, one per column of X
    se: np.ndarray          # classical standard errors
    t: np.ndarray           # coef / se
    p: np.ndarray           # two-sided p-values, t distribution with n - p df
    ci_low: np.ndarray      # 95% confidence interval
    ci_high: np.ndarray
    sigma2: float           # residual variance estimate RSS / (n - p)
    r2: float
    adj_r2: float
    f_stat: float           # test that every coefficient except the intercept is 0
    f_p: float
    df_resid: int
    xtx_inv: np.ndarray
    resid: np.ndarray


def add_intercept(X) -> np.ndarray:
    """Prepend a column of ones."""
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    return np.column_stack([np.ones(len(X)), X])


def ols(X, y, confidence: float = 0.95) -> OLSResult:
    """Fit y = X beta + noise. X must already contain an intercept column (first column of ones)."""
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    n, p = X.shape
    if n <= p:
        raise ValueError("need more rows than columns")
    xtx_inv = np.linalg.inv(X.T @ X)
    coef = xtx_inv @ X.T @ y
    resid = y - X @ coef
    rss = float(resid @ resid)
    df = n - p
    sigma2 = rss / df
    se = np.sqrt(sigma2 * np.diag(xtx_inv))
    t = coef / se
    pval = 2 * stats.t.sf(np.abs(t), df)
    q = stats.t.ppf(0.5 + confidence / 2, df)
    tss = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - rss / tss
    adj_r2 = 1 - (rss / df) / (tss / (n - 1))
    f_stat = ((tss - rss) / (p - 1)) / (rss / df) if p > 1 else np.nan
    f_p = float(stats.f.sf(f_stat, p - 1, df)) if p > 1 else np.nan
    return OLSResult(coef, se, t, pval, coef - q * se, coef + q * se, sigma2, r2, adj_r2,
                     float(f_stat), f_p, df, xtx_inv, resid)


def robust_se(X, resid, kind: str = "HC1") -> np.ndarray:
    """Heteroscedasticity-consistent (sandwich) standard errors, White (1980).

    HC0: (X'X)^-1 X' diag(e^2) X (X'X)^-1. HC1 multiplies HC0 by n / (n - p).
    """
    X, e = np.asarray(X, dtype=float), np.asarray(resid, dtype=float)
    n, p = X.shape
    bread = np.linalg.inv(X.T @ X)
    meat = X.T @ (X * (e ** 2)[:, None])
    cov = bread @ meat @ bread
    if kind == "HC1":
        cov *= n / (n - p)
    elif kind != "HC0":
        raise ValueError("kind must be 'HC0' or 'HC1'")
    return np.sqrt(np.diag(cov))


def vif(X_no_intercept) -> np.ndarray:
    """Variance inflation factor of each column: 1 / (1 - R^2 of that column on the others)."""
    Z = np.asarray(X_no_intercept, dtype=float)
    out = []
    for j in range(Z.shape[1]):
        others = add_intercept(np.delete(Z, j, axis=1))
        out.append(1 / (1 - ols(others, Z[:, j]).r2))
    return np.array(out)


def mean_and_prediction_interval(res: OLSResult, x0, confidence: float = 0.95):
    """For a new row x0 (with intercept entry), return (fit, mean CI, prediction interval)."""
    x0 = np.asarray(x0, dtype=float)
    fit = float(x0 @ res.coef)
    h = float(x0 @ res.xtx_inv @ x0)
    q = stats.t.ppf(0.5 + confidence / 2, res.df_resid)
    se_mean = np.sqrt(res.sigma2 * h)
    se_pred = np.sqrt(res.sigma2 * (1 + h))
    return fit, (fit - q * se_mean, fit + q * se_mean), (fit - q * se_pred, fit + q * se_pred)
