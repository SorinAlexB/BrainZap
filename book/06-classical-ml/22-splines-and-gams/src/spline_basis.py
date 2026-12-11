"""Polynomial and spline bases from scratch (chapter 6.22, Part A).

Every function returns a design matrix WITHOUT an intercept column unless stated, so a model is
`y ~ 1 + basis(x)`. The chapter is built so that further smoothers (step functions, smoothing splines,
local regression) can be added as new functions in this module and new steps in the README.
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- polynomials
class OrthoPoly:
    """Orthogonal polynomial basis of a given degree, built by QR of the Vandermonde matrix.

    fit(x) learns the transformation; transform(x_new) applies it to new points. The columns are
    orthonormal and orthogonal to the constant on the fitting data, so they are uncorrelated.
    """

    def __init__(self, degree: int):
        self.degree = degree

    def fit(self, x) -> "OrthoPoly":
        x = np.asarray(x, float)
        self.center_, self.scale_ = x.mean(), x.std() or 1.0
        V = self._vander(x)
        _, R = np.linalg.qr(V)
        self.R_ = R
        return self

    def _vander(self, x) -> np.ndarray:
        z = (np.asarray(x, float) - self.center_) / self.scale_
        return np.vander(z, self.degree + 1, increasing=True)

    def transform(self, x) -> np.ndarray:
        Q = np.linalg.solve(self.R_.T, self._vander(x).T).T      # V R^{-1}
        return Q[:, 1:]


def poly_basis(x, degree: int) -> np.ndarray:
    """Raw polynomial columns x, x^2, ..., x^degree (no intercept)."""
    x = np.asarray(x, float)
    return np.vander(x, degree + 1, increasing=True)[:, 1:]


# ------------------------------------------------------- truncated power basis
def truncated_power_basis(x, knots, degree: int = 3) -> np.ndarray:
    """Columns x, ..., x^degree and (x - k)_+^degree for every knot k (no intercept).

    A spline of this form is a degree-`degree` polynomial on each interval between knots, with the value and
    the first degree-1 derivatives continuous at every knot; only the degree-th derivative jumps.
    """
    x = np.asarray(x, float)
    cols = [x ** d for d in range(1, degree + 1)]
    cols += [np.where(x > k, (x - k) ** degree, 0.0) for k in np.atleast_1d(knots)]
    return np.column_stack(cols)


def natural_cubic_basis(x, knots) -> np.ndarray:
    """Natural cubic spline basis for knots xi_1 < ... < xi_K (the first and last are the boundary knots).

    The function is cubic between knots and *linear* outside [xi_1, xi_K]; K - 1 columns, no intercept.
    Built from d_k(x) = [(x - xi_k)_+^3 - (x - xi_K)_+^3] / (xi_K - xi_k) by N_{k+2} = d_k - d_{K-1}.
    """
    x = np.asarray(x, float)
    xi = np.sort(np.asarray(knots, float))
    K = len(xi)

    def d(k):
        return (np.maximum(x - xi[k], 0.0) ** 3 - np.maximum(x - xi[-1], 0.0) ** 3) / (xi[-1] - xi[k])

    cols = [x] + [d(k) - d(K - 2) for k in range(K - 2)]
    return np.column_stack(cols)


# ------------------------------------------------------------------ B-splines
def bspline_knot_vector(lo: float, hi: float, interior, degree: int = 3) -> np.ndarray:
    """Clamped knot vector: the boundary knots repeated degree + 1 times around the interior knots."""
    return np.r_[[lo] * (degree + 1), np.sort(np.asarray(interior, float)), [hi] * (degree + 1)]


def bspline_basis(x, t: np.ndarray, degree: int = 3) -> np.ndarray:
    """All B-spline basis functions of the given degree on knot vector t (Cox-de Boor recursion).

    Returns len(t) - degree - 1 columns that are non-negative and sum to 1 at every x in [t[0], t[-1]].
    Include the intercept implicitly: the columns span constants.
    """
    x = np.clip(np.asarray(x, float), t[0], t[-1])
    n_basis = len(t) - degree - 1
    # degree 0: indicator of [t_i, t_{i+1}); the last non-empty interval is closed on the right
    B = np.zeros((len(x), len(t) - 1))
    for i in range(len(t) - 1):
        if t[i + 1] > t[i]:
            B[:, i] = (x >= t[i]) & (x < t[i + 1])
    last = np.max(np.flatnonzero(t[1:] > t[:-1]))
    B[x == t[-1], last] = 1.0
    for d in range(1, degree + 1):
        Bn = np.zeros((len(x), len(t) - d - 1))
        for i in range(len(t) - d - 1):
            left = right = 0.0
            if t[i + d] > t[i]:
                left = (x - t[i]) / (t[i + d] - t[i]) * B[:, i]
            if t[i + d + 1] > t[i + 1]:
                right = (t[i + d + 1] - x) / (t[i + d + 1] - t[i + 1]) * B[:, i + 1]
            Bn[:, i] = left + right
        B = Bn
    return B[:, :n_basis]


def quantile_knots(x, n_interior: int) -> np.ndarray:
    """Interior knots at equally spaced quantiles of x, a common default."""
    return np.quantile(np.asarray(x, float), np.linspace(0, 1, n_interior + 2)[1:-1])


# -------------------------------------------------------------- fitting helpers
def fit_ols(B: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least squares of y on [1, B]; returns the coefficient vector (intercept first)."""
    D = np.column_stack([np.ones(len(B)), B])
    return np.linalg.lstsq(D, y, rcond=None)[0]


def predict_ols(beta: np.ndarray, B: np.ndarray) -> np.ndarray:
    return beta[0] + B @ beta[1:]


def cv_mse(make_basis, x, y, n_splits: int = 5, seed: int = 0) -> float:
    """K-fold CV mean squared error of the regression of y on [1, make_basis(x)] (random folds)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    folds = np.random.default_rng(seed).permutation(len(x)) % n_splits
    err = 0.0
    for f in range(n_splits):
        te = folds == f
        beta = fit_ols(make_basis(x[~te]), y[~te])
        err += np.sum((y[te] - predict_ols(beta, make_basis(x[te]))) ** 2)
    return err / len(x)


def cubic_spline_cv_curve(x, y, ks, n_splits: int = 5, seed: int = 0) -> dict[int, float]:
    """CV MSE of a cubic truncated-power spline for each number of interior knots in ks (quantile knots)."""
    return {k: cv_mse(lambda z, k=k: truncated_power_basis(z, quantile_knots(x, k)) if k else poly_basis(z, 3),
                      x, y, n_splits, seed) for k in ks}
