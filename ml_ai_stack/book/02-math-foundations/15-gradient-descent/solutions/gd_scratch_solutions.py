"""Reference solutions for the chapter 2.15 exercises.

Exercise 1. f''(x) = 10. One step: the error factor 1 - 10 eta must be 0, so eta = 0.1.
  Convergence: |1 - 10 eta| < 1, so eta < 2/10 = 0.2.

Exercise 2. After k steps the error is rho^k times the start with rho = (kappa - 1)/(kappa + 1),
  so k = ceil(log(reduction) / log(rho)). Starting on the slowest eigenvector makes this exact.

Exercise 3. See gd_backtracking. The Armijo condition always holds for a small enough eta
  (by the first-order Taylor expansion), so the halving loop terminates.

Exercise 4. The objective is J(w, b) = (1/n) sum log-loss + (lam/2)|w|^2. sklearn minimizes
  C sum log-loss + (1/2)|w|^2 = n C [ (1/n) sum log-loss + |w|^2 / (2 n C) ], the same
  minimizer when lam = 1/(n C). Curvature bound: the log-loss Hessian is at most
  (1/(4n)) Z^T Z with Z = [X, 1], plus lam I, so eta = 1/L with
  L = lambda_max(Z^T Z)/(4n) + lam is safe.

Exercise 5. A mini-batch gradient is an unbiased estimate of the full gradient, but its
  noise does not vanish at the optimum. With a constant step the iterates wander in a
  neighbourhood whose size grows with lr; shrinking the step removes most of that jitter.
"""
from __future__ import annotations

import math

import numpy as np

from gd_scratch import gradient_descent


def exercise1() -> tuple[float, float]:
    curvature = 10.0
    return 1 / curvature, 2 / curvature


def predicted_steps(kappa: float, reduction: float) -> int:
    rho = (kappa - 1) / (kappa + 1)
    return math.ceil(math.log(reduction) / math.log(rho))


def measured_steps(kappa: float, reduction: float) -> int:
    """GD at lr = 2/(1 + kappa) on f = 0.5 x^T diag(1, kappa) x from (1, 0)."""
    A = np.diag([1.0, kappa])
    path = gradient_descent(lambda x: A @ x, [1.0, 0.0], 2 / (1 + kappa), 100_000)
    d = np.linalg.norm(path, axis=1)
    return int(np.nonzero(d <= reduction * (1 + 1e-9))[0][0])


def gd_backtracking(f, grad, x0, steps: int, c: float = 1e-4) -> np.ndarray:
    x = np.array(x0, dtype=float)
    path = [x.copy()]
    for _ in range(steps):
        g = grad(x)
        if np.linalg.norm(g) < 1e-12:
            break
        eta, fx, g2 = 1.0, f(x), g @ g
        while f(x - eta * g) > fx - c * eta * g2:
            eta /= 2
        x = x - eta * g
        path.append(x.copy())
    return np.array(path)


def rosenbrock(v) -> float:
    x, y = v
    return (1 - x) ** 2 + 100 * (y - x**2) ** 2


def rosenbrock_grad(v) -> np.ndarray:
    x, y = v
    return np.array([-2 * (1 - x) - 400 * x * (y - x**2), 200 * (y - x**2)])


def fit_logistic_gd(X, y, lam: float, steps: int) -> tuple[np.ndarray, float]:
    """Labels y in {0, 1}. Returns (weights, intercept)."""
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    n, d = X.shape
    Z = np.column_stack([X, np.ones(n)])
    L = np.linalg.eigvalsh(Z.T @ Z).max() / (4 * n) + lam
    mask = np.r_[np.ones(d), 0.0]                       # do not penalize the intercept

    def grad(theta):
        p = 1 / (1 + np.exp(-(Z @ theta)))
        return Z.T @ (p - y) / n + lam * mask * theta

    theta = gradient_descent(grad, np.zeros(d + 1), 1 / L, steps, tol=1e-10)[-1]
    return theta[:d], float(theta[d])


def sgd_linear_regression(X, y, lr: float, batch_size: int, epochs: int, seed: int = 0,
                          decay: bool = False) -> np.ndarray:
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    rng = np.random.default_rng(seed)
    n, d = X.shape
    w = np.zeros(d)
    for epoch in range(epochs):
        step = lr / (1 + epoch) if decay else lr
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            r = X[idx] @ w - y[idx]
            w -= step * 2 / len(idx) * (X[idx].T @ r)
    return w
