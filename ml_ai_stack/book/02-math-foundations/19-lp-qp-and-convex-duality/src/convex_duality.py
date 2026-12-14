"""LP and QP duality and convex conjugates, from chapter 2.19."""
from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.optimize import linprog, minimize


def minimax_gap(Phi: np.ndarray) -> tuple[float, float]:
    """(max_y min_x, min_x max_y) of a payoff table Phi[x, y]; the first never exceeds the second."""
    return float(Phi.min(axis=0).max()), float(Phi.max(axis=1).min())


def lp_primal(c, A, b):
    """min c^T x subject to A x <= b, x free. Returns (x, value)."""
    res = linprog(c, A_ub=A, b_ub=b, bounds=[(None, None)] * len(c), method="highs")
    if not res.success:
        raise ValueError(res.message)
    return res.x, float(res.fun)


def lp_dual(c, A, b):
    """Dual of the LP above: max -b^T lam subject to A^T lam = -c, lam >= 0. Returns (lam, value)."""
    A = np.asarray(A, dtype=float)
    res = linprog(b, A_eq=A.T, b_eq=-np.asarray(c, dtype=float), bounds=[(0, None)] * A.shape[0], method="highs")
    if not res.success:
        raise ValueError(res.message)
    return res.x, float(-res.fun)


def qp_primal(Q, c, A, b):
    """min 1/2 x^T Q x + c^T x subject to A x <= b (Q positive definite), by SLSQP. Returns (x, value)."""
    Q, c, A, b = (np.asarray(v, dtype=float) for v in (Q, c, A, b))
    f = lambda x: 0.5 * x @ Q @ x + c @ x
    cons = {"type": "ineq", "fun": lambda x: b - A @ x, "jac": lambda x: -A}
    res = minimize(f, np.zeros(len(c)), jac=lambda x: Q @ x + c, constraints=[cons], method="SLSQP",
                   options={"ftol": 1e-14, "maxiter": 500})
    return res.x, float(res.fun)


def qp_dual(Q, c, A, b):
    """Maximize the dual function g(lam) = -1/2 (c + A^T lam)^T Q^-1 (c + A^T lam) - b^T lam over lam >= 0.

    Returns (lam, dual value, primal x recovered as -Q^-1 (c + A^T lam)).
    """
    Q, c, A, b = (np.asarray(v, dtype=float) for v in (Q, c, A, b))
    Qi = np.linalg.inv(Q)

    def neg_g(lam):
        r = c + A.T @ lam
        return 0.5 * r @ Qi @ r + b @ lam

    def grad(lam):
        return A @ (Qi @ (c + A.T @ lam)) + b

    res = minimize(neg_g, np.zeros(len(b)), jac=grad, bounds=[(0, None)] * len(b), method="L-BFGS-B",
                   options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 1000})
    lam = res.x
    return lam, float(-res.fun), -Qi @ (c + A.T @ lam)


def conjugate_grid(f: Callable[[np.ndarray], np.ndarray], s: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """f*(s) = sup_x (s x - f(x)) approximated by a maximum over `grid` (1-D)."""
    fx = f(grid)
    return np.array([np.max(si * grid - fx) for si in np.atleast_1d(s)])


def biconjugate_grid(f, grid: np.ndarray, sgrid: np.ndarray) -> np.ndarray:
    """f**(x) on `grid`: conjugate twice, using `sgrid` as the dual grid."""
    fstar = conjugate_grid(f, sgrid, grid)
    return np.array([np.max(x * sgrid - fstar) for x in grid])


def ridge_primal(X, y, lam):
    """argmin 1/2 |Xw - y|^2 + lam/2 |w|^2 by the normal equations."""
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)


def ridge_dual(X, y, lam):
    """Fenchel dual of ridge regression.

    The dual variable alpha maximizes -f*(alpha) - g*(-X^T alpha) with f*(a) = a^T y + |a|^2 / 2 and
    g*(s) = |s|^2 / (2 lam). Returns (alpha, dual value, primal weights w = -X^T alpha / lam).
    """
    n = X.shape[0]
    alpha = -np.linalg.solve(np.eye(n) + X @ X.T / lam, y)
    value = float(-(alpha @ y + 0.5 * alpha @ alpha) - (X.T @ alpha) @ (X.T @ alpha) / (2 * lam))
    return alpha, value, -X.T @ alpha / lam
