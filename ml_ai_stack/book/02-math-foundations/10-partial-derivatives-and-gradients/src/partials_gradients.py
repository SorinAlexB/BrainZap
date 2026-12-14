"""Partial derivatives, gradients and directional derivatives (chapter 2.10).

Convention: a gradient has the same shape as the input vector (a 1-D NumPy
array), which is also what PyTorch stores in `.grad`.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

Scalar = Callable[[np.ndarray], float]


def partial_derivative(f: Scalar, x, i: int, h: float = 1e-6) -> float:
    """Central-difference estimate of the i-th partial derivative of f at x."""
    x = np.asarray(x, dtype=float)
    e = np.zeros_like(x)
    e[i] = h
    return (f(x + e) - f(x - e)) / (2 * h)


def numerical_gradient(f: Scalar, x, h: float = 1e-6) -> np.ndarray:
    """Vector of central-difference partial derivatives, same shape as x."""
    x = np.asarray(x, dtype=float)
    return np.array([partial_derivative(f, x, i, h) for i in range(x.size)])


def directional_derivative(f: Scalar, x, u, h: float = 1e-6) -> float:
    """Rate of change of f at x per unit distance moved along direction u.

    u is normalized first, so only its direction matters.
    """
    x = np.asarray(x, dtype=float)
    u = np.asarray(u, dtype=float)
    norm = np.linalg.norm(u)
    if norm == 0:
        raise ValueError("direction must be non-zero")
    u = u / norm
    return (f(x + h * u) - f(x - h * u)) / (2 * h)


def steepest_direction(f: Scalar, x, n_dirs: int = 3600) -> np.ndarray:
    """Brute force, 2-D only: the unit direction (out of n_dirs evenly spaced
    angles) with the largest directional derivative at x."""
    angles = np.linspace(0, 2 * np.pi, n_dirs, endpoint=False)
    dirs = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    rates = [directional_derivative(f, x, u) for u in dirs]
    return dirs[int(np.argmax(rates))]


def mse_loss(w, X, y) -> float:
    """Mean squared error of the linear model X @ w against targets y."""
    r = np.asarray(X) @ np.asarray(w) - np.asarray(y)
    return float(np.mean(r ** 2))


def mse_grad(w, X, y) -> np.ndarray:
    """Exact gradient of mse_loss with respect to w: (2/n) X^T (X w - y)."""
    X = np.asarray(X, dtype=float)
    r = X @ np.asarray(w, dtype=float) - np.asarray(y, dtype=float)
    return 2.0 / X.shape[0] * (X.T @ r)
