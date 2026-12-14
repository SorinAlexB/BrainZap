"""Matrix calculus identities with a finite-difference checker (chapter 2.12).

Convention ("gradient layout"): the gradient of a scalar f with respect to a
vector or matrix X has the same shape as X, entry (i, j) = df / dX[i, j].
This is what PyTorch stores in X.grad.
"""
from __future__ import annotations

from typing import Callable

import numpy as np


def numerical_grad(f: Callable[[np.ndarray], float], X, h: float = 1e-6) -> np.ndarray:
    """Central-difference gradient of a scalar f with respect to every entry of X."""
    X = np.array(X, dtype=float)
    G = np.empty_like(X)
    for idx in np.ndindex(X.shape):
        old = X[idx]
        X[idx] = old + h
        fp = f(X)
        X[idx] = old - h
        fm = f(X)
        X[idx] = old
        G[idx] = (fp - fm) / (2 * h)
    return G


def _spd(rng, n):
    M = rng.normal(size=(n, n))
    return M @ M.T + n * np.eye(n)


def _softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


# Each identity: inputs(rng) -> dict of fixed arrays plus the variable "V";
# f(V, **fixed) -> scalar; grad(V, **fixed) -> array shaped like V.
IDENTITIES = [
    {"name": "a^T x", "grad_text": "a",
     "inputs": lambda r: {"V": r.normal(size=4), "a": r.normal(size=4)},
     "f": lambda V, a: a @ V, "grad": lambda V, a: a},
    {"name": "x^T A x", "grad_text": "(A + A^T) x",
     "inputs": lambda r: {"V": r.normal(size=4), "A": r.normal(size=(4, 4))},
     "f": lambda V, A: V @ A @ V, "grad": lambda V, A: (A + A.T) @ V},
    {"name": "||A x - b||^2", "grad_text": "2 A^T (A x - b)",
     "inputs": lambda r: {"V": r.normal(size=3), "A": r.normal(size=(5, 3)), "b": r.normal(size=5)},
     "f": lambda V, A, b: np.sum((A @ V - b) ** 2), "grad": lambda V, A, b: 2 * A.T @ (A @ V - b)},
    {"name": "a^T X b", "grad_text": "a b^T",
     "inputs": lambda r: {"V": r.normal(size=(3, 4)), "a": r.normal(size=3), "b": r.normal(size=4)},
     "f": lambda V, a, b: a @ V @ b, "grad": lambda V, a, b: np.outer(a, b)},
    {"name": "tr(A X)", "grad_text": "A^T",
     "inputs": lambda r: {"V": r.normal(size=(3, 4)), "A": r.normal(size=(4, 3))},
     "f": lambda V, A: np.trace(A @ V), "grad": lambda V, A: A.T},
    {"name": "tr(A X B)", "grad_text": "A^T B^T",
     "inputs": lambda r: {"V": r.normal(size=(3, 4)), "A": r.normal(size=(2, 3)), "B": r.normal(size=(4, 2))},
     "f": lambda V, A, B: np.trace(A @ V @ B), "grad": lambda V, A, B: A.T @ B.T},
    {"name": "tr(X^T A X)", "grad_text": "(A + A^T) X",
     "inputs": lambda r: {"V": r.normal(size=(4, 3)), "A": r.normal(size=(4, 4))},
     "f": lambda V, A: np.trace(V.T @ A @ V), "grad": lambda V, A: (A + A.T) @ V},
    {"name": "||X||_F^2", "grad_text": "2 X",
     "inputs": lambda r: {"V": r.normal(size=(3, 4))},
     "f": lambda V: np.sum(V ** 2), "grad": lambda V: 2 * V},
    {"name": "||X W - Y||_F^2 (in W)", "grad_text": "2 X^T (X W - Y)",
     "inputs": lambda r: {"V": r.normal(size=(3, 2)), "X": r.normal(size=(6, 3)), "Y": r.normal(size=(6, 2))},
     "f": lambda V, X, Y: np.sum((X @ V - Y) ** 2), "grad": lambda V, X, Y: 2 * X.T @ (X @ V - Y)},
    {"name": "log |det X|", "grad_text": "X^-T",
     "inputs": lambda r: {"V": _spd(r, 4) + 0.3 * r.normal(size=(4, 4))},
     "f": lambda V: np.linalg.slogdet(V)[1], "grad": lambda V: np.linalg.inv(V).T},
    {"name": "a^T X^-1 b", "grad_text": "-X^-T a b^T X^-T",
     "inputs": lambda r: {"V": _spd(r, 4) + 0.3 * r.normal(size=(4, 4)), "a": r.normal(size=4), "b": r.normal(size=4)},
     "f": lambda V, a, b: a @ np.linalg.solve(V, b),
     "grad": lambda V, a, b: -np.linalg.inv(V).T @ np.outer(a, b) @ np.linalg.inv(V).T},
    {"name": "logsumexp(z)", "grad_text": "softmax(z)",
     "inputs": lambda r: {"V": r.normal(size=5)},
     "f": lambda V: V.max() + np.log(np.sum(np.exp(V - V.max()))), "grad": lambda V: _softmax(V)},
    {"name": "-y . log softmax(z)", "grad_text": "softmax(z) - y",
     "inputs": lambda r: {"V": r.normal(size=5), "y": np.eye(5)[2]},
     "f": lambda V, y: -y @ np.log(_softmax(V)), "grad": lambda V, y: _softmax(V) - y},
]


def check_identity(identity: dict, seed: int = 0) -> float:
    """Max absolute difference between the closed-form gradient and central differences."""
    rng = np.random.default_rng(seed)
    args = identity["inputs"](rng)
    V = args.pop("V")
    analytic = identity["grad"](V, **args)
    numeric = numerical_grad(lambda M: identity["f"](M, **args), V)
    return float(np.max(np.abs(analytic - numeric)))


def linear_layer_backward(X, W, G):
    """Backward pass of Y = X W^T + b (PyTorch's nn.Linear layout).

    X: (n, d_in) inputs, W: (d_out, d_in) weights, G = dL/dY: (n, d_out).
    Returns (dL/dX, dL/dW, dL/db).
    """
    X, W, G = (np.asarray(a, dtype=float) for a in (X, W, G))
    return G @ W, G.T @ X, G.sum(axis=0)


def least_squares_normal_equations(X, y, lam: float = 0.0) -> np.ndarray:
    """Minimizer of ||X w - y||^2 + lam ||w||^2: solve (X^T X + lam I) w = X^T y."""
    X = np.asarray(X, dtype=float)
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ np.asarray(y, dtype=float))


def jacobian_Ax_wrt_A(x, m: int) -> np.ndarray:
    """d(Ax)_i / dA_jk = delta_ij x_k, as a tensor of shape (m, m, n) = (output) + (input shape of A)."""
    x = np.asarray(x, dtype=float)
    return np.einsum("ij,k->ijk", np.eye(m), x)


def jacobian_gram_wrt_R(R) -> np.ndarray:
    """d(R^T R)_pq / dR_ij = delta_pj R_iq + R_ip delta_qj, as a tensor of shape (n, n, m, n)."""
    R = np.asarray(R, dtype=float)
    m, n = R.shape
    I = np.eye(n)
    return np.einsum("pj,iq->pqij", I, R) + np.einsum("ip,qj->pqij", R, I)


def contract_with_upstream(G, T) -> np.ndarray:
    """dL/dX_kl = sum_ij G_ij dF_ij/dX_kl: contract the upstream gradient G with the Jacobian tensor T."""
    G = np.asarray(G, dtype=float)
    return np.tensordot(G, T, axes=G.ndim)


def weighted_residual_grad(x, A, W, s) -> np.ndarray:
    """Gradient (same shape as s) of (x - A s)^T W (x - A s) for symmetric W: -2 A^T W (x - A s)."""
    return -2 * A.T @ W @ (x - A @ s)


def det_grad(X) -> np.ndarray:
    """Gradient of det X: det(X) * X^{-T}, from d det X = det(X) tr(X^{-1} dX)."""
    return np.linalg.det(X) * np.linalg.inv(X).T
