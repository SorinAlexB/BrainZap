"""Reference solutions for the chapter 6.2 exercises.

Exercise 1 (written). L(w) = (1/n) sum_i (a_i^T w - y_i)^2. By the chain rule,
dL/dw_j = (1/n) sum_i 2 (a_i^T w - y_i) a_ij, which stacked over j is
(2/n) X^T (X w - y). At the optimum X^T r = 0 for the residual r = y - X w.
The first column of X is all ones, so its row of X^T r = 0 says sum_i r_i = 0.

Exercise 4 (written). With a duplicated column, X^T X is singular, so the
normal equations have infinitely many solutions: any w whose two duplicated
weights have the same sum gives the same predictions. lstsq returns the one
with the smallest norm, which splits the weight equally between the copies.
"""
from __future__ import annotations

import numpy as np


def residual_sum(X: np.ndarray, y: np.ndarray) -> float:
    """Exercise 1: sum of least-squares residuals (zero when X has a ones column)."""
    w, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(np.sum(y - X @ w))


def simple_regression(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Exercise 2: (intercept, slope) with slope = cov(x, y) / var(x)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    dx, dy = x - x.mean(), y - y.mean()
    slope = float(dx @ dy / (dx @ dx))
    return float(y.mean() - slope * x.mean()), slope


def fit_minibatch_sgd(X: np.ndarray, y: np.ndarray, lr: float, epochs: int = 50,
                      batch_size: int = 16, seed: int = 0) -> np.ndarray:
    """Exercise 3: mini-batch stochastic gradient descent on the MSE.

    Each epoch shuffles the rows and takes one gradient step per batch, using
    the gradient of the batch's mean squared error. The learning rate decays
    as lr / (1 + epoch) so the noise of the batch gradients averages out.
    """
    rng = np.random.default_rng(seed)
    n, d = X.shape
    w = np.zeros(d)
    for epoch in range(epochs):
        step = lr / (1 + epoch)
        for batch in np.array_split(rng.permutation(n), max(1, n // batch_size)):
            Xb, yb = X[batch], y[batch]
            w -= step * 2.0 / len(batch) * (Xb.T @ (Xb @ w - yb))
    return w


def min_norm_solution(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exercise 4: the minimum-norm least-squares solution, w = pinv(X) y."""
    return np.linalg.pinv(X) @ y


def householder_qr(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exercise 5: thin QR decomposition by Householder reflections.

    For each column k, a reflection H = I - 2 v v^T / (v^T v) maps the part of
    column k on and below the diagonal onto a multiple of e_1, zeroing the
    entries below the diagonal. The product of the reflections is Q.
    Returns Q with shape (n, d) and orthonormal columns, and upper-triangular R (d, d).
    """
    R = np.array(X, dtype=float)
    n, d = R.shape
    if n < d:
        raise ValueError("need at least as many rows as columns")
    Q = np.eye(n)
    for k in range(d):
        x = R[k:, k]
        v = x.copy()
        # Add the norm with the sign of x[0] to avoid cancellation.
        v[0] += np.copysign(np.linalg.norm(x), x[0] if x[0] != 0 else 1.0)
        vv = v @ v
        if vv == 0:
            continue
        R[k:, :] -= np.outer(v, 2.0 * (v @ R[k:, :]) / vv)
        Q[:, k:] -= np.outer(Q[:, k:] @ v, 2.0 * v / vv)
    return Q[:, :d], np.triu(R[:d, :])
