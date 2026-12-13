"""Reference solutions for the chapter 7.6 exercises.

Exercise 1. alpha_1 = (0.5 * 1/6, 0.5 * 0.5) = (1/12, 1/4).
alpha_2(fair)   = 1/6 * (1/12 * 0.95 + 1/4 * 0.10) = 0.0173611
alpha_2(loaded) = 0.5 * (1/12 * 0.05 + 1/4 * 0.90) = 0.1145833
p(six, six) = 0.1319444.

Exercise 2. p(z | x) = p(z_T | x) prod_{t<T} p(z_t | z_{t+1}, x_{1:t}) because,
given z_{t+1}, z_t is independent of the future observations. By Bayes,
p(z_t = i | z_{t+1} = j, x_{1:t}) is proportional to p(z_t = i | x_{1:t}) A_ij,
which is alpha_hat_t(i) A_ij.

Exercise 3. pi = (0.4, 0.6, 0), A = [[1, 0, 0], [0, 0.5, 0.5], [0, 0, 1]], one
symbol. The possible paths are (0, 0) with probability 0.4, (1, 1) with 0.3,
(1, 2) with 0.3. Marginals: t = 1 favours state 1 (0.6), t = 2 favours
state 0 (0.4), but 1 -> 0 has probability 0. Viterbi returns (0, 0).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

from hmm_scratch import casino_hmm, forward


def prob_two_sixes() -> float:
    """p(x_1 = six, x_2 = six) under the casino HMM, by hand."""
    a1 = np.array([0.5 / 6, 0.5 * 0.5])
    a2_fair = (1 / 6) * (a1[0] * 0.95 + a1[1] * 0.10)
    a2_loaded = 0.5 * (a1[0] * 0.05 + a1[1] * 0.90)
    return float(a2_fair + a2_loaded)


def sample_posterior_paths(pi, A, B, x, n: int, seed: int = 0) -> np.ndarray:
    """n state paths drawn from p(z | x) by forward filtering, backward sampling."""
    rng = np.random.default_rng(seed)
    alpha, _, _ = forward(pi, A, B, x)
    T, K = alpha.shape
    paths = np.empty((n, T), dtype=int)
    for s in range(n):
        paths[s, -1] = rng.choice(K, p=alpha[-1])
        for t in range(T - 2, -1, -1):
            w = alpha[t] * A[:, paths[s, t + 1]]
            paths[s, t] = rng.choice(K, p=w / w.sum())
    return paths


def impossible_posterior_example():
    """(pi, A, B, x) where per-position posterior argmaxes form an impossible path."""
    pi = np.array([0.4, 0.6, 0.0])
    A = np.array([[1.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.0, 0.0, 1.0]])
    B = np.ones((3, 1))
    x = np.array([0, 0])
    return pi, A, B, x


def _gauss_emissions(means, sds, y):
    return norm.pdf(np.asarray(y)[:, None], loc=means, scale=sds)      # shape (T, K)


def gaussian_hmm_forward(pi, A, means, sds, y):
    """Scaled forward pass with Gaussian emissions; returns (alpha_hat, c, log-likelihood)."""
    E = _gauss_emissions(means, sds, y)
    T, K = E.shape
    alpha, c = np.empty((T, K)), np.empty(T)
    a = pi * E[0]
    c[0] = a.sum(); alpha[0] = a / c[0]
    for t in range(1, T):
        a = (alpha[t - 1] @ A) * E[t]
        c[t] = a.sum(); alpha[t] = a / c[t]
    return alpha, c, float(np.log(c).sum())


def fit_gaussian_hmm(y, init, n_iter: int = 100):
    """Baum-Welch for Gaussian emissions. init = (pi, A, means, sds). Returns params and history."""
    pi, A, means, sds = (np.array(p, dtype=float) for p in init)
    y = np.asarray(y, float)
    history = []
    for _ in range(n_iter):
        E = _gauss_emissions(means, sds, y)
        alpha, c, ll = gaussian_hmm_forward(pi, A, means, sds, y)
        history.append(ll)
        T, K = E.shape
        beta = np.empty((T, K)); beta[-1] = 1.0
        for t in range(T - 2, -1, -1):
            beta[t] = A @ (E[t + 1] * beta[t + 1]) / c[t + 1]
        gamma = alpha * beta
        xi = alpha[:-1, :, None] * A[None] * (E[1:] * beta[1:])[:, None, :] / c[1:, None, None]
        pi = gamma[0]
        A = xi.sum(0) / gamma[:-1].sum(0)[:, None]
        Nk = gamma.sum(0)
        means = gamma.T @ y / Nk
        sds = np.sqrt((gamma * (y[:, None] - means) ** 2).sum(0) / Nk)
    return (pi, A, means, sds), history
