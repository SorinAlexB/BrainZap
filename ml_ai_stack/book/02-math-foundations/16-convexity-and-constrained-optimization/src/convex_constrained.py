"""Convexity checks, Lagrange multipliers and KKT conditions (chapter 2.16)."""
from __future__ import annotations

from typing import Callable

import numpy as np


def chord_violation(f: Callable[[np.ndarray], float], sample: Callable[[np.random.Generator], np.ndarray],
                    n_trials: int = 2000, seed: int = 0) -> float:
    """Largest observed f(t x + (1 - t) y) - [t f(x) + (1 - t) f(y)] over random x, y, t.

    A positive value (beyond rounding) proves f is NOT convex on the sampled region.
    A value <= 0 is evidence, not proof, that it is.
    """
    rng = np.random.default_rng(seed)
    worst = -np.inf
    for _ in range(n_trials):
        x, y, t = sample(rng), sample(rng), rng.random()
        gap = f(t * x + (1 - t) * y) - (t * f(x) + (1 - t) * f(y))
        worst = max(worst, gap)
    return float(worst)


def is_psd(H, tol: float = 1e-10) -> bool:
    """True if the symmetric matrix H is positive semidefinite (all eigenvalues >= -tol)."""
    return bool(np.linalg.eigvalsh(np.asarray(H, dtype=float)).min() >= -tol)


def closest_point_on_hyperplane(a, c: float) -> tuple[np.ndarray, float]:
    """Minimize |x|^2 subject to a . x = c. Lagrange gives x = (c / |a|^2) a.

    Returns (x, lam) for the Lagrangian |x|^2 + lam (a . x - c): stationarity
    2x + lam a = 0 and the constraint give lam = -2c / |a|^2.
    """
    a = np.asarray(a, dtype=float)
    lam = -2 * c / (a @ a)
    return -lam / 2 * a, float(lam)


def max_entropy_with_mean(values, target_mean: float, tol: float = 1e-12) -> tuple[np.ndarray, float]:
    """Distribution p over `values` with the largest entropy whose mean is target_mean.

    Lagrange gives p_i proportional to exp(theta * values_i) (a softmax); theta is found by
    bisection because the mean increases with theta. Returns (p, theta).
    """
    v = np.asarray(values, dtype=float)
    if not v.min() < target_mean < v.max():
        raise ValueError("target mean must lie strictly between min and max of values")

    def dist(theta):
        z = theta * v
        e = np.exp(z - z.max())
        return e / e.sum()

    lo, hi = -1.0, 1.0
    while dist(lo) @ v > target_mean:
        lo *= 2
    while dist(hi) @ v < target_mean:
        hi *= 2
    while hi - lo > tol:
        mid = (lo + hi) / 2
        if dist(mid) @ v < target_mean:
            lo = mid
        else:
            hi = mid
    theta = (lo + hi) / 2
    return dist(theta), float(theta)


def entropy(p) -> float:
    p = np.asarray(p, dtype=float)
    nz = p[p > 0]
    return float(-np.sum(nz * np.log(nz)))


def projected_gradient_nnls(A, b, steps: int = 5000) -> np.ndarray:
    """Minimize |A x - b|^2 subject to x >= 0 by projected gradient descent:
    a gradient step with lr = 1/L, then clip negative entries to 0."""
    A, b = np.asarray(A, dtype=float), np.asarray(b, dtype=float)
    L = 2 * np.linalg.eigvalsh(A.T @ A).max()
    x = np.zeros(A.shape[1])
    for _ in range(steps):
        x = np.maximum(x - (2 * A.T @ (A @ x - b)) / L, 0.0)
    return x


def nnls_kkt_residuals(A, b, x) -> dict:
    """KKT check for min |Ax - b|^2 s.t. x >= 0 (constraint g_i = -x_i <= 0).

    Stationarity gives the multipliers mu = grad f(x). Returns the worst violation of
    primal feasibility (x >= 0), dual feasibility (mu >= 0) and complementary
    slackness (mu_i x_i = 0).
    """
    A, b, x = (np.asarray(t, dtype=float) for t in (A, b, x))
    mu = 2 * A.T @ (A @ x - b)
    return {"primal": float(max(0.0, -x.min())),
            "dual": float(max(0.0, -mu.min())),
            "complementary": float(np.max(np.abs(mu * x)))}
