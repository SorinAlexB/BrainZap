"""Bayesian linear regression (chapter 7.10).

Model: y = Phi w + eps, eps ~ N(0, sigma2 I), prior w ~ N(m0, S0).
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve


def poly_features(x, degree: int) -> np.ndarray:
    """Columns 1, x, ..., x^degree."""
    x = np.asarray(x, dtype=float).ravel()
    return np.vander(x, degree + 1, increasing=True)


def posterior(Phi, y, m0, S0, sigma2: float) -> tuple[np.ndarray, np.ndarray]:
    """Posterior N(mN, SN): SN = (S0^-1 + Phi^T Phi / sigma2)^-1, mN = SN (S0^-1 m0 + Phi^T y / sigma2)."""
    Phi, y = np.asarray(Phi, dtype=float), np.asarray(y, dtype=float)
    S0inv = np.linalg.inv(S0)
    SN = np.linalg.inv(S0inv + Phi.T @ Phi / sigma2)
    mN = SN @ (S0inv @ np.asarray(m0, dtype=float) + Phi.T @ y / sigma2)
    return mN, SN


def sequential_posterior(Phi, y, m0, S0, sigma2: float):
    """Update one observation at a time; the prior of step t is the posterior of step t - 1."""
    m, S = np.asarray(m0, dtype=float), np.asarray(S0, dtype=float)
    for phi, yi in zip(np.asarray(Phi, dtype=float), np.asarray(y, dtype=float)):
        m, S = posterior(phi[None, :], [yi], m, S, sigma2)
    return m, S


def predictive(Phis, mN, SN, sigma2: float, noisy: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Predictive mean phi^T mN and variance phi^T SN phi (+ sigma2 for a noisy observation)."""
    Phis = np.asarray(Phis, dtype=float)
    mean = Phis @ mN
    var = np.einsum("ij,jk,ik->i", Phis, SN, Phis) + (sigma2 if noisy else 0.0)
    return mean, var


def map_ridge(Phi, y, lam: float) -> np.ndarray:
    """Ridge regression (Phi^T Phi + lam I)^-1 Phi^T y."""
    Phi = np.asarray(Phi, dtype=float)
    return np.linalg.solve(Phi.T @ Phi + lam * np.eye(Phi.shape[1]), Phi.T @ np.asarray(y, dtype=float))


def log_evidence(Phi, y, m0, S0, sigma2: float) -> float:
    """log N(y | Phi m0, Phi S0 Phi^T + sigma2 I), by a Cholesky factorization of the N x N matrix."""
    Phi, y = np.asarray(Phi, dtype=float), np.asarray(y, dtype=float)
    K = Phi @ S0 @ Phi.T + sigma2 * np.eye(len(y))
    r = y - Phi @ np.asarray(m0, dtype=float)
    c = cho_factor(K, lower=True)
    logdet = 2.0 * np.sum(np.log(np.diag(c[0])))
    return float(-0.5 * (r @ cho_solve(c, r) + logdet + len(y) * np.log(2 * np.pi)))


def log_evidence_weight_space(Phi, y, m0, S0, sigma2: float) -> float:
    """Same quantity with only p x p solves, using the matrix inversion and determinant lemmas.

    det(sigma2 I + Phi S0 Phi^T) = sigma2^N det(S0) det(S0^-1 + Phi^T Phi / sigma2).
    """
    Phi, y = np.asarray(Phi, dtype=float), np.asarray(y, dtype=float)
    N = len(y)
    S0inv = np.linalg.inv(S0)
    A = S0inv + Phi.T @ Phi / sigma2                      # posterior precision
    m0 = np.asarray(m0, dtype=float)
    mN = np.linalg.solve(A, S0inv @ m0 + Phi.T @ y / sigma2)
    data_fit = (y - Phi @ mN) @ (y - Phi @ mN) / sigma2 + (mN - m0) @ S0inv @ (mN - m0)
    logdet = N * np.log(sigma2) + np.linalg.slogdet(S0)[1] + np.linalg.slogdet(A)[1]
    return float(-0.5 * (data_fit + logdet + N * np.log(2 * np.pi)))


def kernel_predict(Phi, y, Phis, S0, sigma2: float):
    """The function-space route: a GP with kernel k(x, x') = phi(x)^T S0 phi(x') and zero mean."""
    Phi, Phis, y = np.asarray(Phi, dtype=float), np.asarray(Phis, dtype=float), np.asarray(y, dtype=float)
    K = Phi @ S0 @ Phi.T + sigma2 * np.eye(len(y))
    Ks = Phis @ S0 @ Phi.T
    mean = Ks @ np.linalg.solve(K, y)
    cov = Phis @ S0 @ Phis.T - Ks @ np.linalg.solve(K, Ks.T)
    return mean, cov


def evidence_maximization(Phi, y, alpha: float = 1.0, lam: float = 1.0, iters: int = 500, tol: float = 1e-10):
    """MacKay's fixed-point updates for noise precision alpha = 1/sigma2 and weight precision lam (S0 = I / lam, m0 = 0)."""
    Phi, y = np.asarray(Phi, dtype=float), np.asarray(y, dtype=float)
    N = len(y)
    eig = np.linalg.eigvalsh(Phi.T @ Phi)
    for _ in range(iters):
        mN, _ = posterior(Phi, y, np.zeros(Phi.shape[1]), np.eye(Phi.shape[1]) / lam, 1.0 / alpha)
        gamma = np.sum(alpha * eig / (lam + alpha * eig))
        lam_new = gamma / (mN @ mN)
        alpha_new = (N - gamma) / np.sum((y - Phi @ mN) ** 2)
        done = abs(lam_new - lam) < tol * lam and abs(alpha_new - alpha) < tol * alpha
        lam, alpha = lam_new, alpha_new
        if done:
            break
    return alpha, lam
