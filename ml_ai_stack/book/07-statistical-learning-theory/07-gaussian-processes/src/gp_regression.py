"""Gaussian process regression from scratch (Rasmussen and Williams 2006, Algorithm 2.1).

Kernel: squared exponential k(x, z) = sf2 * exp(-||x - z||^2 / (2 ell^2)),
observations y = f(x) + eps with eps ~ N(0, sn2). Hyperparameters are handled
on the log scale: theta = (log ell, log sf2, log sn2).
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.optimize import minimize


def sq_dists(X: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Matrix of squared Euclidean distances ||x_i - z_j||^2."""
    X, Z = np.atleast_2d(X), np.atleast_2d(Z)
    d2 = (X**2).sum(1)[:, None] + (Z**2).sum(1)[None, :] - 2 * X @ Z.T
    return np.maximum(d2, 0.0)


def se_kernel(X: np.ndarray, Z: np.ndarray, ell: float = 1.0, sf2: float = 1.0) -> np.ndarray:
    """Squared-exponential (RBF) covariance sf2 * exp(-||x - z||^2 / (2 ell^2))."""
    return sf2 * np.exp(-0.5 * sq_dists(X, Z) / ell**2)


def sample_prior(X: np.ndarray, n: int, rng: np.random.Generator, ell: float = 1.0,
                 sf2: float = 1.0, jitter: float = 1e-8) -> np.ndarray:
    """n function draws f ~ N(0, K) at the inputs X, shape (n, len(X))."""
    K = se_kernel(X, X, ell, sf2) + jitter * np.eye(len(X))
    L = np.linalg.cholesky(K)
    return (L @ rng.standard_normal((len(X), n))).T


def gp_predict(K: np.ndarray, Ks: np.ndarray, Kss: np.ndarray, y: np.ndarray,
               sn2: float) -> tuple[np.ndarray, np.ndarray, float]:
    """GP posterior for any kernel, given its Gram matrices.

    K = k(X, X) (n x n), Ks = k(X, X*) (n x m), Kss = k(X*, X*) (m x m).
    Returns the posterior mean and covariance of f(X*) and log p(y | X):
    L = chol(K + sn2 I), alpha = L^T \\ (L \\ y), mean = Ks^T alpha,
    v = L \\ Ks, cov = Kss - v^T v,
    log p(y) = -y^T alpha / 2 - sum log L_ii - n log(2 pi) / 2.
    """
    n = len(y)
    L = np.linalg.cholesky(K + sn2 * np.eye(n))
    alpha = cho_solve((L, True), y)
    mean = Ks.T @ alpha
    v = solve_triangular(L, Ks, lower=True)
    cov = Kss - v.T @ v
    lml = -0.5 * y @ alpha - np.sum(np.log(np.diag(L))) - 0.5 * n * np.log(2 * np.pi)
    return mean, cov, float(lml)


def gp_posterior(X: np.ndarray, y: np.ndarray, Xs: np.ndarray, ell: float, sf2: float,
                 sn2: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Posterior mean and covariance of f(Xs) under the SE kernel, and log p(y | X)."""
    return gp_predict(se_kernel(X, X, ell, sf2), se_kernel(X, Xs, ell, sf2),
                      se_kernel(Xs, Xs, ell, sf2), y, sn2)


def lml_terms(theta: np.ndarray, X: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """The three terms of log p(y | X, theta): data fit, complexity penalty, constant."""
    ell, sf2, sn2 = np.exp(theta)
    n = len(X)
    L = np.linalg.cholesky(se_kernel(X, X, ell, sf2) + sn2 * np.eye(n))
    alpha = cho_solve((L, True), y)
    return float(-0.5 * y @ alpha), float(-np.sum(np.log(np.diag(L)))), -0.5 * n * np.log(2 * np.pi)


def log_marginal_likelihood(theta: np.ndarray, X: np.ndarray, y: np.ndarray,
                            return_grad: bool = False):
    """log p(y | X, theta) and optionally its gradient in theta = (log ell, log sf2, log sn2).

    Gradient: d/dtheta_j = 0.5 tr((alpha alpha^T - K^{-1}) dK/dtheta_j).
    """
    ell, sf2, sn2 = np.exp(theta)
    n = len(X)
    D2 = sq_dists(X, X)
    Kf = sf2 * np.exp(-0.5 * D2 / ell**2)
    K = Kf + sn2 * np.eye(n)
    L = np.linalg.cholesky(K)
    alpha = cho_solve((L, True), y)
    lml = -0.5 * y @ alpha - np.sum(np.log(np.diag(L))) - 0.5 * n * np.log(2 * np.pi)
    if not return_grad:
        return float(lml)
    W = np.outer(alpha, alpha) - cho_solve((L, True), np.eye(n))
    dK = [Kf * D2 / ell**2,          # d K / d log ell
          Kf,                        # d K / d log sf2
          sn2 * np.eye(n)]           # d K / d log sn2
    grad = np.array([0.5 * np.sum(W * d) for d in dK])
    return float(lml), grad


def fit_hyperparameters(X: np.ndarray, y: np.ndarray, theta0, n_restarts: int = 0,
                        seed: int = 0) -> tuple[np.ndarray, float]:
    """Maximize the log marginal likelihood with L-BFGS-B from theta0 (plus random restarts)."""
    rng = np.random.default_rng(seed)
    starts = [np.asarray(theta0, float)] + [rng.uniform(-3, 2, 3) for _ in range(n_restarts)]
    best_theta, best = None, -np.inf
    for t0 in starts:
        res = minimize(lambda t: tuple(-v for v in log_marginal_likelihood(t, X, y, True)),
                       t0, jac=True, method="L-BFGS-B", bounds=[(-7, 5)] * 3)
        if -res.fun > best:
            best_theta, best = res.x, -res.fun
    return best_theta, float(best)


def bayes_linreg_predict(Phi: np.ndarray, y: np.ndarray, Phis: np.ndarray, Sigma_p: np.ndarray,
                         sn2: float) -> tuple[np.ndarray, np.ndarray]:
    """Weight-space view: Bayesian linear regression f(x) = phi(x)^T w, w ~ N(0, Sigma_p).

    Posterior over w is N(A^-1 Phi^T y / sn2, A^-1) with A = Phi^T Phi / sn2 + Sigma_p^-1.
    Returns the mean and covariance of f at the rows of Phis.
    """
    A = Phi.T @ Phi / sn2 + np.linalg.inv(Sigma_p)
    w_mean = np.linalg.solve(A, Phi.T @ y) / sn2
    return Phis @ w_mean, Phis @ np.linalg.solve(A, Phis.T)
