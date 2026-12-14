"""Reference solutions for the chapter 7.11 exercises.

Exercise 1. B B^T = [[1, 2], [2, 4]] and adding 0.5 I gives [[1.5, 2], [2, 4.5]]. The eigenvalues are
0.5 and 5.5: the extra variance 5 = |b|^2 is along the direction of b, and the noise 0.5 is everywhere.

Exercise 2. sigma2 = (0.4 + 0.2) / 2 = 0.3. The column norms are sqrt(lambda_i - sigma2) =
sqrt(4.7) and sqrt(1.7).

Exercise 3. B R has the same Gram matrix B B^T, so the covariance and the likelihood are unchanged.
The likelihood only sees the column space and the scales within it.

Exercise 4. PPCA: D M - M (M - 1)/2 + 1. FA: D M - M (M - 1)/2 + D. Full: D (D + 1) / 2.
For M = 3 the factor model has 4 D - 3 parameters against D (D + 1) / 2, which first wins at D = 7
(25 against 28), while D = 6 gives 21 against 21.

Exercise 5. Each row's posterior of z uses only its observed coordinates, B_o and sigma2.
"""
from __future__ import annotations

import numpy as np

from ppca import ppca_loglik, ppca_ml


def marginal_covariance_1d(b, sigma2: float) -> np.ndarray:
    b = np.asarray(b, dtype=float).reshape(-1, 1)
    return b @ b.T + sigma2 * np.eye(len(b))


def ml_noise_and_loading_norms(eigvals, M: int):
    lam = np.sort(np.asarray(eigvals, dtype=float))[::-1]
    s2 = float(lam[M:].mean())
    return s2, np.sqrt(lam[:M] - s2)


def rotation_invariance_gap(X, M: int, seed: int = 0) -> float:
    mu, B, s2 = ppca_ml(X, M)
    R = np.linalg.qr(np.random.default_rng(seed).normal(size=(M, M)))[0]
    return abs(ppca_loglik(X, mu, B, s2) - ppca_loglik(X, mu, B @ R, s2))


def n_parameters(D: int, M: int, model: str) -> int:
    base = D * M - M * (M - 1) // 2
    if model == "ppca":
        return base + 1
    if model == "fa":
        return base + D
    if model == "full":
        return D * (D + 1) // 2
    raise ValueError(model)


def ppca_em_missing(X, M: int, iters: int = 300, seed: int = 0):
    X = np.array(X, dtype=float)
    obs = ~np.isnan(X)
    N, D = X.shape
    mu = np.nanmean(X, axis=0)
    Xf = np.where(obs, X, mu)
    rng = np.random.default_rng(seed)
    B = rng.normal(size=(D, M))
    s2 = 1.0
    for _ in range(iters):
        # E-step: posterior of z from the observed coordinates only
        Ez = np.zeros((N, M))
        Ezz = np.zeros((M, M))
        for n in range(N):
            o = obs[n]
            Bo = B[o]
            Minv = np.linalg.inv(Bo.T @ Bo + s2 * np.eye(M))
            Ez[n] = Minv @ Bo.T @ (X[n, o] - mu[o])
            Ezz += s2 * Minv + np.outer(Ez[n], Ez[n])
        # M-step, row by row for B (each feature uses the rows where it was observed)
        B_new = np.zeros_like(B)
        for d in range(D):
            rows = obs[:, d]
            A = np.zeros((M, M))
            for n in np.where(rows)[0]:
                Minv = np.linalg.inv(B[obs[n]].T @ B[obs[n]] + s2 * np.eye(M))
                A += s2 * Minv + np.outer(Ez[n], Ez[n])
            B_new[d] = np.linalg.solve(A, Ez[rows].T @ (X[rows, d] - mu[d]))
        B = B_new
        resid = np.where(obs, X - mu - Ez @ B.T, 0.0)
        s2 = float(np.sum(resid**2) / obs.sum() + 1e-12)
    return mu, B, s2
