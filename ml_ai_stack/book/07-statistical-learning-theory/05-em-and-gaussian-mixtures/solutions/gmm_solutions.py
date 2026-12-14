"""Reference solutions for the chapter 7.5 exercises.

Exercise 1. r_1(x) = 1 / (1 + exp(-((x - 2)^2 - x^2) / 2)) with equal weights
and variances. x = 0.5: ((x-2)^2 - x^2)/2 = (2.25 - 0.25)/2 = 1, so
r_1 = 1 / (1 + e^-1) = 0.7311. x = 1: the point is equidistant, r_1 = 0.5.

Exercise 2. Lagrangian sum_k N_k log pi_k + lam (1 - sum_k pi_k). Setting the
derivative N_k / pi_k - lam to 0 gives pi_k = N_k / lam; the constraint gives
lam = sum_k N_k = N.

Exercise 3. With equal weights and covariance sigma^2 I,
r_nk = exp(-||x_n - mu_k||^2 / (2 sigma^2)) / sum_j exp(-||x_n - mu_j||^2 / (2 sigma^2)),
a softmax of -distances / (2 sigma^2). As sigma -> 0 the softmax puts all mass
on the smallest distance (ties aside), and mu_k = sum_n r_nk x_n / N_k becomes
the mean of the points assigned to k: the k-means update.

Exercise 5. E-step: r_nk proportional to pi_k prod_i theta_ki^x_ni (1 - theta_ki)^(1 - x_ni)
(computed in logs). M-step: pi_k = N_k / N, theta_k = sum_n r_nk x_n / N_k.
Clipping: if a component's theta_ki reaches exactly 0 or 1, any point with
the opposite bit gets probability 0 and log 0 = -inf; clipping keeps every
log finite (it is a tiny regularization, so monotonicity holds up to it).
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm


def responsibility_1d(x: float, pis, mus, sigmas) -> np.ndarray:
    """p(z = k | x) for a 1-D Gaussian mixture."""
    logp = np.log(pis) + norm.logpdf(x, loc=mus, scale=sigmas)
    return np.exp(logp - logsumexp(logp))


def shared_sigma_responsibilities(X: np.ndarray, means: np.ndarray, sigma: float) -> np.ndarray:
    """Responsibilities with equal weights and covariance sigma^2 I."""
    d2 = ((X[:, None, :] - means[None, :, :]) ** 2).sum(-1)
    logits = -d2 / (2 * sigma**2)
    return np.exp(logits - logsumexp(logits, axis=1, keepdims=True))


def sample_gmm(weights, means, covs, n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Draw n points: z ~ Categorical(weights), then x ~ N(means[z], covs[z])."""
    rng = np.random.default_rng(seed)
    z = rng.choice(len(weights), size=n, p=weights)
    X = np.empty((n, np.shape(means)[1]))
    for k in range(len(weights)):
        idx = z == k
        X[idx] = rng.multivariate_normal(means[k], covs[k], size=idx.sum())
    return X, z


def fit_bernoulli_mixture(X: np.ndarray, K: int, n_iter: int = 100, seed: int = 0):
    """EM for a mixture of products of Bernoullis. Returns (weights, theta, history)."""
    rng = np.random.default_rng(seed)
    X = np.asarray(X, float)
    n, D = X.shape
    weights = np.full(K, 1.0 / K)
    theta = rng.uniform(0.25, 0.75, size=(K, D))
    history = []
    for _ in range(n_iter):
        lt = np.log(theta)
        l1t = np.log1p(-theta)
        log_joint = np.log(weights) + X @ lt.T + (1 - X) @ l1t.T
        log_px = logsumexp(log_joint, axis=1)
        history.append(float(log_px.sum()))
        resp = np.exp(log_joint - log_px[:, None])
        Nk = resp.sum(0)
        weights = Nk / n
        theta = np.clip((resp.T @ X) / Nk[:, None], 1e-6, 1 - 1e-6)
    return weights, theta, history
