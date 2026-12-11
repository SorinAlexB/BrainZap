"""Taylor polynomials, their error, the quadratic model and the descent lemma
(chapter 2.13)."""
from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np


def taylor_eval(derivs: Sequence[float], a: float, x: float) -> float:
    """Evaluate sum_k derivs[k] / k! * (x - a)^k, where derivs[k] = f^(k)(a)."""
    total, term = 0.0, 1.0
    for k, d in enumerate(derivs):
        if k > 0:
            term *= (x - a) / k          # builds (x - a)^k / k! without overflow
        total += d * term
    return total


def exp_taylor(x: float, n: int, a: float = 0.0) -> float:
    """Degree-n Taylor polynomial of exp around a (every derivative is e^a)."""
    return taylor_eval([math.exp(a)] * (n + 1), a, x)


def exp_lagrange_bound(x: float, n: int, a: float = 0.0) -> float:
    """Lagrange bound on |exp(x) - T_n(x)|: max of e^xi over [a, x] times |x-a|^(n+1)/(n+1)!."""
    return math.exp(max(a, x)) * abs(x - a) ** (n + 1) / math.factorial(n + 1)


def log1p_partial_sum(x: float, n: int) -> float:
    """sum_{k=1}^{n} (-1)^(k+1) x^k / k, the Taylor series of log(1 + x) at 0."""
    return sum((-1) ** (k + 1) * x**k / k for k in range(1, n + 1))


def quadratic_model(f_x: float, grad, hess, h) -> float:
    """Second-order Taylor model f(x) + grad . h + 0.5 h^T H h."""
    h = np.asarray(h, dtype=float)
    return float(f_x + np.dot(grad, h) + 0.5 * h @ np.asarray(hess) @ h)


def descent_lemma_bound(f_x: float, grad, eta: float, L: float) -> float:
    """Upper bound on f(x - eta grad) for an L-smooth f:
    f(x) - eta (1 - L eta / 2) |grad|^2."""
    g2 = float(np.dot(grad, grad))
    return f_x - eta * (1 - L * eta / 2) * g2


def logistic_loss(w, X, y) -> float:
    """Mean logistic loss log(1 + exp(-y_i x_i . w)) with labels y_i in {-1, +1}."""
    m = -np.asarray(y) * (np.asarray(X) @ np.asarray(w))
    return float(np.mean(np.logaddexp(0.0, m)))


def logistic_grad(w, X, y) -> np.ndarray:
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    m = -y * (X @ w)
    s = 1.0 / (1.0 + np.exp(-m))         # sigmoid(m)
    return X.T @ (-y * s) / X.shape[0]


def logistic_smoothness(X) -> float:
    """L = lambda_max(X^T X) / (4 n): an upper bound on every Hessian eigenvalue,
    because sigmoid' <= 1/4."""
    X = np.asarray(X, dtype=float)
    return float(np.linalg.eigvalsh(X.T @ X).max() / (4 * X.shape[0]))


def newton_1d(fprime: Callable[[float], float], fsecond: Callable[[float], float],
              x0: float, steps: int) -> list[float]:
    """Iterates of Newton's method x <- x - f'(x) / f''(x) for minimizing f."""
    xs = [x0]
    for _ in range(steps):
        x = xs[-1]
        xs.append(x - fprime(x) / fsecond(x))
    return xs


def derivative_tensors(f, x0, order: int) -> list[np.ndarray]:
    """[f(x0), gradient, Hessian, third-derivative tensor, ...] up to `order`, by nested autograd.

    `f` must map a 1-D torch tensor to a scalar tensor. The k-th entry has shape (n,) * k.
    """
    import torch
    funcs = [f]
    for _ in range(order):
        prev = funcs[-1]
        funcs.append(lambda x, prev=prev: torch.autograd.functional.jacobian(prev, x, create_graph=True))
    x = torch.tensor(np.asarray(x0, dtype=float), dtype=torch.float64)
    return [g(x).detach().numpy() for g in funcs]


def taylor_nd(derivs, delta, order: int) -> float:
    """sum_{k <= order} D^k f(x0)[delta, ..., delta] / k!  (each tensor contracted with delta k times)."""
    from math import factorial
    delta = np.asarray(delta, dtype=float)
    total = float(derivs[0])
    for k in range(1, order + 1):
        T = np.asarray(derivs[k])
        for _ in range(k):
            T = np.tensordot(T, delta, axes=([-1], [0]))
        total += float(T) / factorial(k)
    return total
