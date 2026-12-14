"""Outliers, leverage, influence, partial residuals and Durbin-Watson, from scratch (chapter 3.18)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class Diagnostics:
    coef: np.ndarray
    fitted: np.ndarray
    resid: np.ndarray
    leverage: np.ndarray
    sigma2: float
    standardized: np.ndarray      # e_i / (sigma sqrt(1 - h_ii)), "internally studentized"
    studentized: np.ndarray       # externally studentized (sigma estimated without case i)
    cooks: np.ndarray
    n: int
    p: int


def hat_matrix(X: np.ndarray) -> np.ndarray:
    """H = X (X'X)^-1 X', computed from a thin QR factorisation as Q Q'."""
    Q, _ = np.linalg.qr(np.asarray(X, float))
    return Q @ Q.T


def diagnostics(X: np.ndarray, y: np.ndarray) -> Diagnostics:
    """OLS fit and per-case diagnostics. X must include the intercept column."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    n, p = X.shape
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    fitted = X @ coef
    e = y - fitted
    h = np.diag(hat_matrix(X)).copy()
    sigma2 = float(e @ e) / (n - p)
    r = e / np.sqrt(sigma2 * (1 - h))
    t = r * np.sqrt((n - p - 1) / (n - p - r ** 2))
    cooks = r ** 2 * h / (p * (1 - h))
    return Diagnostics(coef, fitted, e, h, sigma2, r, t, cooks, n, p)


def leave_one_out_cooks(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Cook's distance by brute force: refit without case i and measure how far the fitted
    values of all n cases move, in units of p * sigma^2."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    n, p = X.shape
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    fitted = X @ coef
    sigma2 = float(((y - fitted) ** 2).sum()) / (n - p)
    out = np.empty(n)
    for i in range(n):
        keep = np.arange(n) != i
        c_i, *_ = np.linalg.lstsq(X[keep], y[keep], rcond=None)
        d = fitted - X @ c_i
        out[i] = d @ d / (p * sigma2)
    return out


def cooks_cutoff(n: int, p: int) -> float:
    """Rule of thumb 4 / (n - p - 1) for flagging influential cases."""
    return 4.0 / (n - p - 1)


def durbin_watson(resid: np.ndarray) -> float:
    """d = sum (e_t - e_{t-1})^2 / sum e_t^2; about 2 (1 - rho_1)."""
    e = np.asarray(resid, float)
    return float(np.sum(np.diff(e) ** 2) / np.sum(e ** 2))


def ar1_noise(n: int, rho: float, sd: float = 1.0, seed: int = 0) -> np.ndarray:
    """Stationary AR(1) errors e_t = rho e_{t-1} + u_t with marginal sd `sd`."""
    rng = np.random.default_rng(seed)
    u = rng.normal(0, sd * np.sqrt(1 - rho ** 2), n)
    e = np.empty(n)
    e[0] = rng.normal(0, sd)
    for t in range(1, n):
        e[t] = rho * e[t - 1] + u[t]
    return e


def partial_residuals(X: np.ndarray, y: np.ndarray, j: int) -> np.ndarray:
    """Partial residual for column j of X: e_i + beta_j x_ij."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return (y - X @ coef) + coef[j] * X[:, j]


def r_squared_of_fit(x: np.ndarray, z: np.ndarray, degree: int) -> float:
    """R^2 of a polynomial of the given degree fitted to z against x."""
    c = np.polyfit(x, z, degree)
    res = z - np.polyval(c, x)
    return float(1 - (res ** 2).sum() / ((z - z.mean()) ** 2).sum())


def resid_qq_correlation(resid: np.ndarray) -> float:
    """Correlation of sorted standardised residuals with normal quantiles at (i - 0.5)/n."""
    z = np.sort((resid - resid.mean()) / resid.std(ddof=1))
    q = stats.norm.ppf((np.arange(1, len(z) + 1) - 0.5) / len(z))
    return float(np.corrcoef(q, z)[0, 1])
