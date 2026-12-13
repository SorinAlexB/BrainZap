"""Reference solutions for the chapter 2.8 exercises.

Exercise 1. (a) A = diag(2, -3). A^T A = diag(4, 9), so sigma = 3, 2 with
v1 = e2, v2 = e1. u1 = A e2 / 3 = (0, -1), u2 = A e1 / 2 = (1, 0). The minus sign
moves into U; singular values are never negative.
(b) B = [[1, 1], [1, 1]] = 2 * u v^T with u = v = (1, 1)/sqrt(2). sigma = 2, 0; rank 1.

Exercise 2. Q^T Q = I has all eigenvalues 1, so all singular values of an
orthogonal Q are 1 (it rotates, it does not stretch). For symmetric
A = Q diag(lam) Q^T, A^T A = Q diag(lam^2) Q^T, so sigma_i = |lam_i|; for PSD A
they equal the eigenvalues. Signs of negative eigenvalues go into U.

Exercise 3. Power iteration on A^T A, applied as x -> A^T (A x), converges to v1
at rate (sigma_2 / sigma_1)^2 per step. Never forming A^T A keeps the cost at two
matrix-vector products per step, but the accuracy limit of the A^T A route remains.

Exercise 5. The A^T A route has absolute error about eps * sigma_1^2 in sigma_i^2,
so a relative error in sigma_i of roughly eps * (sigma_1 / sigma_i)^2 / 2: fine for
sigma_i = 1e-4, useless below about 1e-8. The library SVD has absolute error about
eps * sigma_1, i.e. relative error eps * sigma_1 / sigma_i.
"""
from __future__ import annotations

import numpy as np

from svd_scratch import svd_via_eig


def hand_svds() -> dict[str, list[float]]:
    """Exercise 1 singular values."""
    return {"diag": [3.0, 2.0], "ones": [2.0, 0.0]}


def singular_values_of_symmetric(eigs) -> np.ndarray:
    """Singular values (descending) of a symmetric matrix with the given eigenvalues."""
    return np.sort(np.abs(np.asarray(eigs, dtype=float)))[::-1]


def svd_via_power(A: np.ndarray, k: int, iters: int = 2000, seed: int = 0):
    """Top-k singular triples by power iteration on A^T A (applied, never formed), with deflation."""
    A = np.asarray(A, dtype=float)
    rng = np.random.default_rng(seed)
    U, S, V = [], [], []
    for _ in range(k):
        v = rng.normal(size=A.shape[1])
        for _ in range(iters):
            w = A.T @ (A @ v)
            for vj in V:                          # deflate: stay orthogonal to found v's
                w -= (vj @ w) * vj
            nw = np.linalg.norm(w)
            if nw == 0:
                break
            v_new = w / nw
            done = np.linalg.norm(v_new - v) < 1e-13
            v = v_new
            if done:
                break
        sigma = np.linalg.norm(A @ v)
        U.append(A @ v / sigma)
        S.append(sigma)
        V.append(v)
    return np.column_stack(U), np.array(S), np.vstack(V)


def rank_for_energy(s, frac: float) -> int:
    """Smallest k with sigma_1^2 + ... + sigma_k^2 >= frac * (sum of all sigma_i^2)."""
    s = np.asarray(s, dtype=float)
    if not 0 < frac <= 1:
        raise ValueError("frac must be in (0, 1]")
    energy = np.cumsum(s ** 2) / np.sum(s ** 2)
    return int(np.searchsorted(energy, frac - 1e-12) + 1)


def eig_route_errors(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """True singular values 1, 1e-2, ..., 1e-12 and the relative errors of the two routes."""
    rng = np.random.default_rng(seed)
    true = np.logspace(0, -12, 7)
    U, _ = np.linalg.qr(rng.normal(size=(20, 7)))
    V, _ = np.linalg.qr(rng.normal(size=(7, 7)))
    A = (U * true) @ V.T
    ev = np.sqrt(np.clip(np.linalg.eigvalsh(A.T @ A), 0, None))[::-1]
    lib = np.linalg.svd(A, compute_uv=False)
    return true, np.abs(ev - true) / true, np.abs(lib - true) / true
