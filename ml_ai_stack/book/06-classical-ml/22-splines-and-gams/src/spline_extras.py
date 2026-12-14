"""Step functions, smoothing splines, local regression and pointwise bands (chapter 6.22, Steps 1, 7, 8, 9)."""
from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.interpolate import make_smoothing_spline
from scipy.optimize import brentq

from gam_scratch import PSplineTerm
from spline_basis import cv_mse, poly_basis, quantile_knots, truncated_power_basis


# ----------------------------------------------------------- pointwise bands (Step 1)
def ols_mean_band(X, y, X0, level: float = 0.95):
    """Least squares y ~ X; pointwise confidence interval for the mean response at rows X0 (t quantile, n - p df).

    Returns (fit, lower, upper). Var(fhat(x0)) = sigma2 * x0' (X'X)^-1 x0.
    """
    X, y, X0 = (np.asarray(a, dtype=float) for a in (X, y, X0))
    n, p = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    sigma2 = float(((y - X @ beta) ** 2).sum() / (n - p))
    se = np.sqrt(sigma2 * np.einsum("ij,jk,ik->i", X0, XtX_inv, X0))
    fit = X0 @ beta
    t = stats.t.ppf(0.5 + level / 2, n - p)
    return fit, fit - t * se, fit + t * se


def logistic_fit(X, y, n_iter: int = 50):
    """Maximum likelihood logistic regression by Newton / IRLS; returns (beta, covariance (X'WX)^-1)."""
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    beta = np.zeros(X.shape[1])
    for _ in range(n_iter):
        p = 1 / (1 + np.exp(-X @ beta))
        W = p * (1 - p)
        H = X.T @ (X * W[:, None])
        step = np.linalg.solve(H, X.T @ (y - p))
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            break
    p = 1 / (1 + np.exp(-X @ beta))
    return beta, np.linalg.inv(X.T @ (X * (p * (1 - p))[:, None]))


def logistic_prob_band(X, y, X0, z: float = 2.0):
    """Logistic regression y ~ X. Band for P(y=1|x0): eta +- z se(eta) on the logit scale, mapped through the sigmoid."""
    beta, cov = logistic_fit(X, y)
    X0 = np.asarray(X0, dtype=float)
    eta = X0 @ beta
    se = np.sqrt(np.einsum("ij,jk,ik->i", X0, cov, X0))
    sig = lambda v: 1 / (1 + np.exp(-v))
    return sig(eta), sig(eta - z * se), sig(eta + z * se)


# ----------------------------------------------------------- step functions (Step 7)
def step_edges(x, n_bins: int) -> np.ndarray:
    """Interior cut points at equally spaced quantiles of x (what pd.qcut uses)."""
    return np.quantile(np.asarray(x, dtype=float), np.linspace(0, 1, n_bins + 1)[1:-1])


def step_basis(x, edges) -> np.ndarray:
    """Indicator columns for bins 2..B (bin 1 is the baseline absorbed by the intercept)."""
    b = np.searchsorted(edges, np.asarray(x, dtype=float), side="right")
    return (b[:, None] == np.arange(1, len(edges) + 1)[None, :]).astype(float)


def step_cv_mse(x, y, n_bins: int, n_splits: int = 5, seed: int = 0) -> float:
    edges = step_edges(x, n_bins)
    return cv_mse(lambda z: step_basis(z, edges), x, y, n_splits, seed)


def cubic_spline_cv_mse(x, y, n_params: int, n_splits: int = 5, seed: int = 0) -> float:
    """CV MSE of a cubic truncated-power spline with n_params coefficients in all (n_params - 4 interior knots)."""
    k = n_params - 4
    make = (lambda z: truncated_power_basis(z, quantile_knots(x, k))) if k > 0 else (lambda z: poly_basis(z, 3))
    return cv_mse(make, x, y, n_splits, seed)


# ----------------------------------------------------------- smoothing splines (Step 8)
def smoother_matrix(x, lam: float) -> np.ndarray:
    """S_lambda with yhat = S y for the smoothing spline minimizing sum (y - g(x))^2 + lam * integral g''^2.

    Built column by column by smoothing the unit vectors; x must be strictly increasing.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    S = np.empty((n, n))
    for i in range(n):
        e = np.zeros(n)
        e[i] = 1.0
        S[:, i] = make_smoothing_spline(x, e, lam=lam)(x)
    return S


def smoothing_df(x, lam: float) -> float:
    """Effective degrees of freedom tr(S_lambda), from 2 (lam -> infinity, a line) up to n (lam -> 0)."""
    return float(np.trace(smoother_matrix(x, lam)))


def loocv_shortcut(S: np.ndarray, y) -> float:
    """Leave-one-out error of a linear smoother: mean(((y_i - yhat_i) / (1 - S_ii))^2)."""
    y = np.asarray(y, dtype=float)
    return float(np.mean(((y - S @ y) / (1 - np.diag(S))) ** 2))


def loocv_brute(x, y, lam: float) -> float:
    """The same quantity by refitting n times, each time with one point left out.

    A smoothing spline is a natural spline, linear beyond its outermost data points, so a left-out end point is
    predicted by linear extrapolation (scipy's BSpline would otherwise continue the last cubic piece).
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    err = 0.0
    for i in range(len(x)):
        keep = np.arange(len(x)) != i
        g = make_smoothing_spline(x[keep], y[keep], lam=lam)
        lo, hi = x[keep][0], x[keep][-1]
        if x[i] < lo:
            pred = g(lo) + g.derivative()(lo) * (x[i] - lo)
        elif x[i] > hi:
            pred = g(hi) + g.derivative()(hi) * (x[i] - hi)
        else:
            pred = g(x[i])
        err += (y[i] - pred) ** 2
    return float(err / len(x))


def lambda_for_df(x, target_df: float, lo: float = 1e-8, hi: float = 1e6) -> float:
    """The lambda whose smoothing spline has the requested effective degrees of freedom (df decreases in lambda)."""
    f = lambda t: smoothing_df(x, np.exp(t)) - target_df
    return float(np.exp(brentq(f, np.log(lo), np.log(hi), xtol=1e-6)))


# ----------------------------------------------------------- additive-model ANOVA (Step 8)
def semiparametric_fit(X, y, smooth, lam: float = 1.0, n_basis: int = 10, linear=None) -> dict:
    """y ~ intercept + linear terms + penalized B-spline smooths, as one penalized least-squares problem.

    smooth: indices of features given a P-spline term (centred, second-difference penalty lam);
    linear: indices entering as plain linear terms (default: every feature not in `smooth` and not excluded).
    Returns rss, edf = tr S and the residual degrees of freedom n - edf.
    """
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    n = len(y)
    linear = [] if linear is None else list(linear)
    cols, pen_blocks = [np.ones(n)], []
    for j in linear:
        cols.append(X[:, j] - X[:, j].mean())
    D = np.column_stack(cols)
    P = np.zeros((D.shape[1], D.shape[1]))
    for j in smooth:
        term = PSplineTerm(n_basis).fit(X[:, j])
        B = term.basis(X[:, j])
        k = D.shape[1]
        D = np.column_stack([D, B])
        P = np.block([[P, np.zeros((k, n_basis))], [np.zeros((n_basis, k)), lam * term.penalty_]])
    A = D.T @ D + P
    beta = np.linalg.solve(A, D.T @ y)
    edf = float(np.trace(np.linalg.solve(A, D.T @ D)))
    rss = float(np.sum((y - D @ beta) ** 2))
    return dict(rss=rss, edf=edf, df_resid=n - edf, n=n)


def anova_f(small: dict, big: dict) -> tuple[float, float, float, float]:
    """Approximate nested F test on effective degrees of freedom: ((RSS0 - RSS1)/(edf1 - edf0)) / (RSS1/(n - edf1))."""
    d1 = big["edf"] - small["edf"]
    F = ((small["rss"] - big["rss"]) / d1) / (big["rss"] / big["df_resid"])
    return float(F), float(d1), float(big["df_resid"]), float(stats.f.sf(F, d1, big["df_resid"]))


# ----------------------------------------------------------- local regression (Step 9)
def loess(x, y, frac: float = 0.5, degree: int = 1, x_eval=None) -> np.ndarray:
    """Local polynomial regression with tricube weights (no robustness iterations).

    For each target x0: take the k = int(frac * n) nearest points, h = the largest distance to them, weight
    w = (1 - (|x - x0| / h)^3)^3 (0 beyond 0.999 h, 1 within 0.001 h, as in statsmodels' lowess), fit a weighted
    polynomial of the given degree in (x - x0) and return its value at x0, the intercept.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    x_eval = x if x_eval is None else np.asarray(x_eval, dtype=float)
    n = len(x)
    k = int(frac * n + 1e-10)
    out = np.empty(len(x_eval))
    for i, x0 in enumerate(x_eval):
        d = np.abs(x - x0)
        idx = np.argsort(d, kind="stable")[:k]
        h = d[idx].max()
        r = d[idx]
        w = np.where(r <= 0.001 * h, 1.0, np.where(r <= 0.999 * h, (1 - (r / h) ** 3) ** 3, 0.0))
        A = np.column_stack([(x[idx] - x0) ** j for j in range(degree + 1)])
        AtW = A.T * w
        out[i] = np.linalg.solve(AtW @ A, AtW @ y[idx])[0]
    return out


def loess_cv_mse(x, y, frac: float, degree: int = 1) -> float:
    """Leave-one-out error of the local fit, refitting without each point (the point is removed from the data)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    err = 0.0
    for i in range(len(x)):
        keep = np.arange(len(x)) != i
        err += (y[i] - loess(x[keep], y[keep], frac, degree, x_eval=x[i:i + 1])[0]) ** 2
    return float(err / len(x))
