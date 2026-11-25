"""Ridge, lasso and elastic net from scratch (chapter 6.4).

Objectives use scikit-learn's scaling so results can be compared directly:

  ridge:        ||y - Xw - b||^2 + alpha * ||w||^2
  lasso:        (1 / (2n)) ||y - Xw - b||^2 + alpha * ||w||_1
  elastic net:  (1 / (2n)) ||y - Xw - b||^2 + alpha * l1_ratio * ||w||_1
                + (alpha * (1 - l1_ratio) / 2) * ||w||^2

The intercept b is never penalized. We handle it by centring X and y, fitting
w without an intercept, and setting b = mean(y) - mean(X) @ w.
"""
from __future__ import annotations

import numpy as np


def _center(X: np.ndarray, y: np.ndarray):
    X, y = np.asarray(X, float), np.asarray(y, float)
    x_mean, y_mean = X.mean(axis=0), y.mean()
    return X - x_mean, y - y_mean, x_mean, y_mean


def ridge_closed_form(X: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
    """Solve (Xc^T Xc + alpha I) w = Xc^T yc on centred data. Returns (w, intercept)."""
    Xc, yc, xm, ym = _center(X, y)
    p = Xc.shape[1]
    w = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(p), Xc.T @ yc)
    return w, float(ym - xm @ w)


def ridge_svd(X: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
    """Ridge through the SVD Xc = U diag(d) V^T: w = V diag(d / (d^2 + alpha)) U^T yc.

    Each direction of least squares is shrunk by the factor d^2 / (d^2 + alpha).
    """
    Xc, yc, xm, ym = _center(X, y)
    U, d, Vt = np.linalg.svd(Xc, full_matrices=False)
    w = Vt.T @ (d / (d ** 2 + alpha) * (U.T @ yc))
    return w, float(ym - xm @ w)


def soft_threshold(z: np.ndarray | float, t: float) -> np.ndarray | float:
    """S(z, t) = sign(z) * max(|z| - t, 0): shrink toward zero by t, and stop at zero."""
    return np.sign(z) * np.maximum(np.abs(z) - t, 0.0)


def lasso_alpha_max(X: np.ndarray, y: np.ndarray, l1_ratio: float = 1.0) -> float:
    """Smallest alpha at which every lasso (or elastic-net) coefficient is zero."""
    Xc, yc, _, _ = _center(X, y)
    return float(np.max(np.abs(Xc.T @ yc)) / (len(yc) * l1_ratio))


def elastic_net_cd(X: np.ndarray, y: np.ndarray, alpha: float, l1_ratio: float = 1.0,
                   max_iter: int = 10_000, tol: float = 1e-10,
                   w0: np.ndarray | None = None) -> tuple[np.ndarray, float, int]:
    """Cyclic coordinate descent for the elastic net (l1_ratio = 1 is the lasso).

    Minimising over one coordinate w_j with the others fixed has the closed form
        w_j = S(rho_j, alpha * l1_ratio) / (z_j + alpha * (1 - l1_ratio)),
    where z_j = ||x_j||^2 / n and rho_j = x_j^T (r + x_j w_j) / n, with r the
    current residual. Stops when no coefficient moved more than tol in a sweep.
    Returns (w, intercept, sweeps used).
    """
    Xc, yc, xm, ym = _center(X, y)
    n, p = Xc.shape
    w = np.zeros(p) if w0 is None else np.array(w0, float)
    z = (Xc ** 2).sum(axis=0) / n
    r = yc - Xc @ w
    l1, l2 = alpha * l1_ratio, alpha * (1 - l1_ratio)
    for sweep in range(1, max_iter + 1):
        max_step = 0.0
        for j in range(p):
            if z[j] == 0:
                continue
            old = w[j]
            rho = Xc[:, j] @ r / n + z[j] * old
            new = soft_threshold(rho, l1) / (z[j] + l2)
            if new != old:
                r -= Xc[:, j] * (new - old)
                w[j] = new
                max_step = max(max_step, abs(new - old))
        if max_step < tol:
            break
    return w, float(ym - xm @ w), sweep


def lasso_cd(X: np.ndarray, y: np.ndarray, alpha: float, **kw) -> tuple[np.ndarray, float, int]:
    """Lasso by coordinate descent: elastic_net_cd with l1_ratio = 1."""
    return elastic_net_cd(X, y, alpha, l1_ratio=1.0, **kw)


def lasso_path(X: np.ndarray, y: np.ndarray, alphas: np.ndarray) -> np.ndarray:
    """Lasso coefficients for each alpha (sorted from large to small), warm-started.

    Returns an array of shape (len(alphas), p).
    """
    alphas = np.sort(np.asarray(alphas, float))[::-1]
    w = np.zeros(np.asarray(X).shape[1])
    out = []
    for a in alphas:
        w, _, _ = lasso_cd(X, y, a, w0=w)
        out.append(w.copy())
    return np.array(out)


def lasso_kkt_violation(X: np.ndarray, y: np.ndarray, w: np.ndarray, alpha: float) -> float:
    """Largest violation of the lasso optimality conditions at w.

    With g_j = x_j^T (y - Xw) / n on centred data, w is optimal exactly when
    g_j = alpha * sign(w_j) for w_j != 0 and |g_j| <= alpha for w_j = 0.
    """
    Xc, yc, _, _ = _center(X, y)
    g = Xc.T @ (yc - Xc @ w) / len(yc)
    nz = w != 0
    v_nz = np.abs(g[nz] - alpha * np.sign(w[nz]))
    v_z = np.maximum(np.abs(g[~nz]) - alpha, 0.0)
    return float(max(v_nz.max(initial=0.0), v_z.max(initial=0.0)))
