"""Eigenvalues by hand and by power iteration, from chapter 2.7 (Eigenvalues and eigenvectors)."""
from __future__ import annotations

import cmath
from typing import Sequence

import numpy as np


def eigenvalues_2x2(A: Sequence[Sequence[float]]) -> tuple[complex, complex]:
    """Roots of the characteristic polynomial lambda^2 - tr(A) lambda + det(A) = 0.

    Returned as complex numbers, larger real part first.
    """
    (a, b), (c, d) = A
    tr, det = a + d, a * d - b * c
    root = cmath.sqrt(tr * tr - 4 * det)
    l1, l2 = (tr + root) / 2, (tr - root) / 2
    return (l1, l2) if l1.real >= l2.real else (l2, l1)


def rayleigh_quotient(A: np.ndarray, x: np.ndarray) -> float:
    """x^T A x / x^T x: the eigenvalue estimate for an approximate eigenvector x."""
    x = np.asarray(x, dtype=float)
    return float(x @ (np.asarray(A, dtype=float) @ x) / (x @ x))


def power_iteration(A: np.ndarray, x0: np.ndarray | None = None, max_iter: int = 1000,
                    tol: float = 1e-12, seed: int = 0) -> tuple[float, np.ndarray, list[float]]:
    """Dominant eigenpair of A by repeated multiplication and normalization.

    Returns (eigenvalue, unit eigenvector, history of eigenvalue estimates).
    Needs a unique eigenvalue of largest absolute value, and x0 not orthogonal
    to its eigenvector. The eigenvalue is estimated by the Rayleigh quotient.
    """
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    x = np.random.default_rng(seed).normal(size=n) if x0 is None else np.asarray(x0, dtype=float)
    x = x / np.linalg.norm(x)
    history: list[float] = []
    lam = rayleigh_quotient(A, x)
    for _ in range(max_iter):
        y = A @ x
        ny = np.linalg.norm(y)
        if ny == 0:
            return 0.0, x, history     # x is in the null space: eigenvalue 0
        x_new = y / ny
        if x_new @ x < 0:              # a negative eigenvalue flips the sign each step
            x_new = -x_new
        lam = rayleigh_quotient(A, x_new)
        history.append(lam)
        if np.linalg.norm(x_new - x) < tol:
            x = x_new
            break
        x = x_new
    return lam, x, history


def top_k_symmetric(A: np.ndarray, k: int, **kwargs) -> tuple[np.ndarray, np.ndarray]:
    """Top-k eigenpairs (by |eigenvalue|) of a symmetric matrix, by power iteration + deflation.

    After finding (lam, q), subtract lam * q q^T, which removes that pair and leaves
    the others unchanged (the eigenvectors of a symmetric matrix are orthogonal).
    """
    B = np.array(A, dtype=float)
    if not np.allclose(B, B.T):
        raise ValueError("deflation this way needs a symmetric matrix")
    vals, vecs = [], []
    for _ in range(k):
        lam, q, _ = power_iteration(B, **kwargs)
        vals.append(lam)
        vecs.append(q)
        B = B - lam * np.outer(q, q)
    return np.array(vals), np.column_stack(vecs)


def stationary_distribution(P: np.ndarray, max_iter: int = 10_000, tol: float = 1e-14) -> np.ndarray:
    """pi with pi P = pi and sum(pi) = 1, for a row-stochastic transition matrix P.

    pi is the left eigenvector for eigenvalue 1; iterate pi <- pi P.
    """
    P = np.asarray(P, dtype=float)
    if not np.allclose(P.sum(axis=1), 1) or (P < 0).any():
        raise ValueError("P must have nonnegative rows summing to 1")
    pi = np.full(P.shape[0], 1.0 / P.shape[0])
    for _ in range(max_iter):
        new = pi @ P
        if np.abs(new - pi).sum() < tol:
            return new
        pi = new
    return pi


def parallelepiped_volume_mc(A: np.ndarray, n_points: int, rng: np.random.Generator) -> float:
    """Monte Carlo volume of {A c : c in [0, 1]^n}: sample the bounding box, keep points whose
    coordinates c = A^-1 x all lie in [0, 1]."""
    n = A.shape[0]
    corners = np.array([A @ np.array(bits, dtype=float) for bits in np.ndindex(*([2] * n))])
    lo, hi = corners.min(axis=0), corners.max(axis=0)
    pts = rng.uniform(lo, hi, size=(n_points, n))
    c = np.linalg.solve(A, pts.T).T
    inside = np.all((c >= 0) & (c <= 1), axis=1)
    return float(inside.mean() * np.prod(hi - lo))


def multiplicities(A) -> dict:
    """{eigenvalue: (algebraic multiplicity, geometric multiplicity)} computed exactly with SymPy."""
    import sympy as sp
    M = sp.Matrix(A)
    n = M.shape[0]
    out = {}
    for lam, alg in M.eigenvals().items():
        geo = n - (M - lam * sp.eye(n)).rank()
        out[lam] = (int(alg), int(geo))
    return out


def qr_algorithm(A: np.ndarray, iters: int = 200) -> np.ndarray:
    """Unshifted QR iteration: A_{k+1} = R_k Q_k = Q_k^T A_k Q_k. Returns the final matrix;
    for a symmetric matrix with distinct |eigenvalues| it approaches a diagonal matrix."""
    Ak = np.array(A, dtype=float)
    for _ in range(iters):
        Q, R = np.linalg.qr(Ak)
        Ak = R @ Q
    return Ak
