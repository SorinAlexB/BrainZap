"""Gradient descent and heavy-ball momentum from scratch (chapter 2.15)."""
from __future__ import annotations

from typing import Callable

import numpy as np

Grad = Callable[[np.ndarray], np.ndarray]


def gradient_descent(grad: Grad, x0, lr: float, steps: int, tol: float | None = None) -> np.ndarray:
    """Run x <- x - lr * grad(x). Returns the iterates as an array of shape (k + 1, d).

    Stops early when |grad(x)| < tol (if tol is given) or when x stops being finite.
    """
    x = np.array(x0, dtype=float)
    path = [x.copy()]
    for _ in range(steps):
        g = grad(x)
        if tol is not None and np.linalg.norm(g) < tol:
            break
        x = x - lr * g
        path.append(x.copy())
        if not np.all(np.isfinite(x)):
            break
    return np.array(path)


def momentum_descent(grad: Grad, x0, lr: float, beta: float, steps: int,
                     tol: float | None = None) -> np.ndarray:
    """Heavy-ball momentum: v <- beta * v - lr * grad(x); x <- x + v. Returns the iterates."""
    x = np.array(x0, dtype=float)
    v = np.zeros_like(x)
    path = [x.copy()]
    for _ in range(steps):
        g = grad(x)
        if tol is not None and np.linalg.norm(g) < tol:
            break
        v = beta * v - lr * g
        x = x + v
        path.append(x.copy())
        if not np.all(np.isfinite(x)):
            break
    return np.array(path)


def quadratic(eigenvalues, angle: float = 0.0) -> np.ndarray:
    """2 x 2 symmetric matrix with the given eigenvalues, eigenvectors rotated by angle."""
    c, s = np.cos(angle), np.sin(angle)
    R = np.array([[c, -s], [s, c]])
    return R @ np.diag(eigenvalues) @ R.T


def gd_contraction(A, lr: float) -> float:
    """Worst-case factor by which the error shrinks per GD step on f = 0.5 x^T A x - b^T x:
    max_i |1 - lr * lambda_i|."""
    eig = np.linalg.eigvalsh(np.asarray(A, dtype=float))
    return float(np.max(np.abs(1 - lr * eig)))


def best_fixed_lr(A) -> float:
    """The step 2 / (lambda_min + lambda_max) that minimizes gd_contraction."""
    eig = np.linalg.eigvalsh(np.asarray(A, dtype=float))
    return float(2 / (eig.min() + eig.max()))


def heavy_ball_params(A) -> tuple[float, float]:
    """Polyak's tuned (lr, beta) for a quadratic with Hessian A:
    lr = 4 / (sqrt(L) + sqrt(mu))^2, beta = ((sqrt(kappa) - 1) / (sqrt(kappa) + 1))^2."""
    eig = np.linalg.eigvalsh(np.asarray(A, dtype=float))
    mu, L = eig.min(), eig.max()
    rk = np.sqrt(L / mu)
    return float(4 / (np.sqrt(L) + np.sqrt(mu)) ** 2), float(((rk - 1) / (rk + 1)) ** 2)


def steps_to_tolerance(path: np.ndarray, x_star, tol: float) -> int | None:
    """First iteration index whose distance to x_star is below tol, or None."""
    d = np.linalg.norm(path - np.asarray(x_star), axis=1)
    hits = np.nonzero(d < tol)[0]
    return int(hits[0]) if hits.size else None


def mse_and_grad(w, X, y) -> tuple[float, np.ndarray]:
    """Mean squared error of X @ w and its gradient (2/n) X^T (X w - y)."""
    r = X @ w - y
    return float(np.mean(r**2)), 2.0 / len(y) * (X.T @ r)
