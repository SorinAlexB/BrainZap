"""Derivatives by hand and by finite differences (chapter 2.9).

Every function takes and returns NumPy arrays or floats, so it works
elementwise on arrays as well as on single numbers.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

Func = Callable[[float], float]

EPS = float(np.finfo(np.float64).eps)        # 2.22e-16, the gap between 1 and the next float


def forward_diff(f: Func, x: float, h: float = 1e-8) -> float:
    """Forward difference (f(x + h) - f(x)) / h. Truncation error O(h)."""
    return (f(x + h) - f(x)) / h


def central_diff(f: Func, x: float, h: float = 1e-5) -> float:
    """Central difference (f(x + h) - f(x - h)) / (2h). Truncation error O(h^2)."""
    return (f(x + h) - f(x - h)) / (2 * h)


def second_diff(f: Func, x: float, h: float = 1e-4) -> float:
    """Central second difference (f(x + h) - 2 f(x) + f(x - h)) / h^2. Error O(h^2)."""
    return (f(x + h) - 2 * f(x) + f(x - h)) / (h * h)


def best_step(kind: str, f_scale: float = 1.0, deriv_scale: float = 1.0, eps: float = EPS) -> float:
    """Step h that minimizes truncation + rounding error.

    kind="forward":  error ~ h M2 / 2 + 2 eps |f| / h   ->  h* = 2 sqrt(eps |f| / M2)
    kind="central":  error ~ h^2 M3 / 6 + eps |f| / h  ->  h* = (3 eps |f| / M3)^(1/3)
    f_scale is |f| near x; deriv_scale is |f''| (forward) or |f'''| (central) near x.
    """
    if kind == "forward":
        return 2.0 * np.sqrt(eps * f_scale / deriv_scale)
    if kind == "central":
        return float(np.cbrt(3.0 * eps * f_scale / deriv_scale))
    raise ValueError("kind must be 'forward' or 'central'")


def error_order(hs, errors) -> float:
    """Slope of log(error) against log(h): the p in error ~ C h^p."""
    slope, _ = np.polyfit(np.log(np.asarray(hs, dtype=float)), np.log(np.asarray(errors, dtype=float)), 1)
    return float(slope)


def check_derivative(f: Func, df: Func, xs, h: float = 1e-5) -> float:
    """Largest relative error between a hand-written derivative df and the central difference of f.

    The denominator max(1, |df|) makes it an absolute error where the derivative is small.
    """
    worst = 0.0
    for x in np.asarray(xs, dtype=float):
        exact = float(df(x))
        approx = float(central_diff(f, x, h))
        worst = max(worst, abs(approx - exact) / max(1.0, abs(exact)))
    return worst


# Functions that appear in every neural network, with derivatives derived in the chapter.

def sigmoid(z):
    """1 / (1 + e^-z), computed without overflow for large |z| (chapter 2.17)."""
    z = np.asarray(z, dtype=float)
    ez = np.exp(-np.abs(z))
    return np.where(z >= 0, 1.0 / (1.0 + ez), ez / (1.0 + ez))


def sigmoid_prime(z):
    """sigma'(z) = sigma(z) (1 - sigma(z)) = sigma(z) sigma(-z)."""
    return sigmoid(z) * sigmoid(-np.asarray(z, dtype=float))


def tanh_prime(z):
    """tanh'(z) = 1 - tanh(z)^2."""
    return 1.0 - np.tanh(z) ** 2


def softplus(z):
    """log(1 + e^z), computed as max(z, 0) + log1p(e^-|z|)."""
    z = np.asarray(z, dtype=float)
    return np.maximum(z, 0.0) + np.log1p(np.exp(-np.abs(z)))


def relu(z):
    """max(z, 0)."""
    return np.maximum(np.asarray(z, dtype=float), 0.0)


def relu_prime(z):
    """1 for z > 0, 0 for z < 0. At z = 0 the derivative does not exist; we return 0, as PyTorch does."""
    return (np.asarray(z, dtype=float) > 0).astype(float)
