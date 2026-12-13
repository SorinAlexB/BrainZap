"""Jacobians, Hessians, the multivariate chain rule and a hand-written
backward pass for a tiny network (chapter 2.11).

Layout: the Jacobian of f: R^n -> R^m is an m x n matrix with
J[i, j] = d f_i / d x_j (one row per output, one column per input).
"""
from __future__ import annotations

from typing import Callable

import numpy as np


def numerical_jacobian(f: Callable[[np.ndarray], np.ndarray], x, h: float = 1e-6) -> np.ndarray:
    """Central-difference Jacobian of a vector-valued f at x, shape (m, n)."""
    x = np.asarray(x, dtype=float)
    cols = []
    for j in range(x.size):
        e = np.zeros_like(x)
        e[j] = h
        cols.append((np.atleast_1d(f(x + e)) - np.atleast_1d(f(x - e))) / (2 * h))
    return np.stack(cols, axis=1)


def numerical_hessian(f: Callable[[np.ndarray], float], x, h: float = 1e-4) -> np.ndarray:
    """Central-difference Hessian of a scalar f at x, shape (n, n), symmetric."""
    x = np.asarray(x, dtype=float)
    n = x.size
    H = np.empty((n, n))
    I = np.eye(n) * h
    for i in range(n):
        for j in range(i, n):
            H[i, j] = H[j, i] = (f(x + I[i] + I[j]) - f(x + I[i] - I[j])
                                 - f(x - I[i] + I[j]) + f(x - I[i] - I[j])) / (4 * h * h)
    return H


def classify_stationary_point(H, tol: float = 1e-8) -> str:
    """'minimum', 'maximum', 'saddle' or 'inconclusive' from the Hessian's eigenvalues."""
    eig = np.linalg.eigvalsh(np.asarray(H, dtype=float))
    if np.all(eig > tol):
        return "minimum"
    if np.all(eig < -tol):
        return "maximum"
    if eig.min() < -tol and eig.max() > tol:
        return "saddle"
    return "inconclusive"


def polar_to_cartesian(v) -> np.ndarray:
    """(r, theta) -> (r cos theta, r sin theta)."""
    r, theta = v
    return np.array([r * np.cos(theta), r * np.sin(theta)])


def polar_jacobian(v) -> np.ndarray:
    """Exact Jacobian of polar_to_cartesian."""
    r, theta = v
    return np.array([[np.cos(theta), -r * np.sin(theta)],
                     [np.sin(theta), r * np.cos(theta)]])


def mlp_forward(params: dict, x, y):
    """One-hidden-layer tanh network with squared error, for a single example.

    z = W1 x + b1, a = tanh(z), y_hat = w2 . a + b2, loss = (y_hat - y)^2.
    Returns (loss, cache) where cache holds the intermediate values.
    """
    x = np.asarray(x, dtype=float)
    z = params["W1"] @ x + params["b1"]
    a = np.tanh(z)
    y_hat = float(params["w2"] @ a + params["b2"])
    loss = (y_hat - y) ** 2
    return loss, {"x": x, "a": a, "y_hat": y_hat, "y": y}


def mlp_backward(params: dict, cache: dict) -> dict:
    """Gradients of the loss with respect to every parameter, by the chain rule
    applied from the loss backwards (reverse mode)."""
    d_yhat = 2.0 * (cache["y_hat"] - cache["y"])      # dL/dy_hat
    d_w2 = d_yhat * cache["a"]                         # y_hat = w2 . a + b2
    d_b2 = d_yhat
    d_a = d_yhat * params["w2"]
    d_z = d_a * (1.0 - cache["a"] ** 2)                # tanh'(z) = 1 - tanh(z)^2
    d_W1 = np.outer(d_z, cache["x"])                   # z = W1 x + b1
    d_b1 = d_z
    return {"W1": d_W1, "b1": d_b1, "w2": d_w2, "b2": d_b2}
