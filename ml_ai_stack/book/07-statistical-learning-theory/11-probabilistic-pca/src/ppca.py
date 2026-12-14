"""Probabilistic PCA and factor analysis (chapter 7.11).

Model: z ~ N(0, I_M), x = B z + mu + eps, eps ~ N(0, sigma2 I) (PPCA) or N(0, diag(psi)) (factor analysis).
Marginal: x ~ N(mu, B B^T + sigma2 I).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import multivariate_normal


def sample_ppca(n: int, B, mu, sigma2: float, seed: int = 0):
    """Draw (x, z) from the generative model."""
    rng = np.random.default_rng(seed)
    B = np.asarray(B, dtype=float)
    z = rng.normal(size=(n, B.shape[1]))
    x = z @ B.T + np.asarray(mu) + rng.normal(scale=np.sqrt(sigma2), size=(n, B.shape[0]))
    return x, z


def ppca_covariance(B, sigma2: float) -> np.ndarray:
    B = np.asarray(B, dtype=float)
    return B @ B.T + sigma2 * np.eye(B.shape[0])


def ppca_ml(X, M: int, ddof: int = 0):
    """Closed-form maximum likelihood (Tipping and Bishop 1999) with the rotation R = I.

    mu = sample mean; sigma2 = mean of the D - M discarded eigenvalues of the sample covariance;
    B = U_M (Lambda_M - sigma2 I)^(1/2).
    ddof=0 gives the exact maximum likelihood; ddof=1 uses the unbiased covariance, as scikit-learn's PCA does.
    """
    X = np.asarray(X, dtype=float)
    mu = X.mean(axis=0)
    S = np.cov(X, rowvar=False, ddof=ddof)
    lam, U = np.linalg.eigh(S)
    order = np.argsort(lam)[::-1]
    lam, U = lam[order], U[:, order]
    sigma2 = float(lam[M:].mean()) if M < len(lam) else 0.0
    B = U[:, :M] * np.sqrt(np.maximum(lam[:M] - sigma2, 0.0))
    return mu, B, sigma2


def ppca_loglik(X, mu, B, sigma2: float) -> float:
    """Average log-likelihood per observation under N(mu, B B^T + sigma2 I)."""
    C = ppca_covariance(B, sigma2)
    return float(multivariate_normal(mean=mu, cov=C).logpdf(np.asarray(X, dtype=float)).mean())


def ppca_posterior(x, mu, B, sigma2: float):
    """p(z | x) = N(M^-1 B^T (x - mu), sigma2 M^-1) with M = B^T B + sigma2 I."""
    B = np.asarray(B, dtype=float)
    Mmat = B.T @ B + sigma2 * np.eye(B.shape[1])
    mean = np.linalg.solve(Mmat, B.T @ (np.asarray(x, dtype=float) - mu).T).T
    return mean, sigma2 * np.linalg.inv(Mmat)


def ppca_em(X, M: int, iters: int = 200, seed: int = 0):
    """EM for PPCA. Returns (mu, B, sigma2, history of mean log-likelihood)."""
    X = np.asarray(X, dtype=float)
    N, D = X.shape
    mu = X.mean(axis=0)
    Xc = X - mu
    rng = np.random.default_rng(seed)
    B = rng.normal(size=(D, M))
    sigma2 = 1.0
    hist = []
    for _ in range(iters):
        Mmat = B.T @ B + sigma2 * np.eye(M)
        Minv = np.linalg.inv(Mmat)
        Ez = Xc @ B @ Minv                                   # N x M, rows E[z_n]
        Ezz = N * sigma2 * Minv + Ez.T @ Ez                   # sum_n E[z_n z_n^T]
        B_new = (Xc.T @ Ez) @ np.linalg.inv(Ezz)
        sigma2 = float((np.sum(Xc**2) - 2 * np.sum((Xc @ B_new) * Ez) + np.trace(Ezz @ B_new.T @ B_new)) / (N * D))
        B = B_new
        hist.append(ppca_loglik(X, mu, B, sigma2))
    return mu, B, sigma2, np.array(hist)


def factor_analysis_em(X, M: int, iters: int = 500, seed: int = 0):
    """EM for factor analysis, x = B z + mu + eps with eps ~ N(0, diag(psi)). Returns (mu, B, psi, history)."""
    X = np.asarray(X, dtype=float)
    N, D = X.shape
    mu = X.mean(axis=0)
    Xc = X - mu
    S = Xc.T @ Xc / N
    rng = np.random.default_rng(seed)
    B = rng.normal(size=(D, M)) * 0.5
    psi = np.diag(S).copy()
    hist = []
    for _ in range(iters):
        C = B @ B.T + np.diag(psi)
        beta = B.T @ np.linalg.inv(C)                         # M x D, E[z | x] = beta (x - mu)
        Ezz = np.eye(M) - beta @ B + beta @ S @ beta.T        # (1/N) sum E[z z^T]
        B = S @ beta.T @ np.linalg.inv(Ezz)
        psi = np.diag(S - B @ beta @ S)
        psi = np.maximum(psi, 1e-6)
        hist.append(ppca_loglik_diag(X, mu, B, psi))
    return mu, B, psi, np.array(hist)


def ppca_loglik_diag(X, mu, B, psi) -> float:
    C = np.asarray(B) @ np.asarray(B).T + np.diag(psi)
    return float(multivariate_normal(mean=mu, cov=C).logpdf(np.asarray(X, dtype=float)).mean())


def subspace_distance(A, B) -> float:
    """Largest principal-angle sine between the column spaces of A and B (0 when they coincide)."""
    Qa, _ = np.linalg.qr(np.asarray(A, dtype=float))
    Qb, _ = np.linalg.qr(np.asarray(B, dtype=float))
    s = np.linalg.svd(Qa.T @ Qb, compute_uv=False)
    return float(np.sqrt(max(0.0, 1.0 - s.min() ** 2)))
