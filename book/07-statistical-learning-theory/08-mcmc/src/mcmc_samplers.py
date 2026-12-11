"""Markov chain Monte Carlo from scratch: Metropolis-Hastings, Gibbs, and diagnostics.

Samplers take an explicit numpy Generator so every run is reproducible.
Diagnostics follow Gelman et al. (2013), Bayesian Data Analysis, 3rd ed., section 11.4-11.5
(split R-hat) and Geyer (1992) (initial positive sequence for the effective sample size).
"""
from __future__ import annotations

from typing import Callable

import numpy as np


def mh_transition_matrix(target: np.ndarray, proposal: np.ndarray) -> np.ndarray:
    """Exact Metropolis-Hastings transition matrix on a finite state space.

    P[i, j] = Q[i, j] min(1, pi_j Q[j, i] / (pi_i Q[i, j])) for j != i; the rejected
    mass stays on the diagonal. `target` need not be normalized.
    """
    pi = np.asarray(target, float)
    Q = np.asarray(proposal, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = (pi[None, :] * Q.T) / (pi[:, None] * Q)
    A = np.where(Q > 0, np.minimum(1.0, np.nan_to_num(ratio, nan=0.0)), 0.0)
    P = Q * A
    np.fill_diagonal(P, 0.0)
    np.fill_diagonal(P, 1.0 - P.sum(axis=1))
    return P


def rw_metropolis(log_target: Callable[[np.ndarray], float], x0, n_steps: int, step: float,
                  rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """Random-walk Metropolis with proposal x' = x + step * N(0, I).

    Returns the chain, shape (n_steps, d), and the fraction of accepted proposals.
    log_target may be unnormalized and may return -inf outside the support.
    """
    x = np.atleast_1d(np.asarray(x0, float)).copy()
    lp = log_target(x)
    out = np.empty((n_steps, x.size))
    accepted = 0
    for t in range(n_steps):
        prop = x + step * rng.standard_normal(x.size)
        lp_prop = log_target(prop)
        if np.log(rng.uniform()) < lp_prop - lp:        # accept with probability min(1, ratio)
            x, lp = prop, lp_prop
            accepted += 1
        out[t] = x
    return out, accepted / n_steps


def gibbs_bivariate_normal(rho: float, n_steps: int, rng: np.random.Generator,
                           x0=(0.0, 0.0)) -> np.ndarray:
    """Gibbs sampler for N(0, [[1, rho], [rho, 1]]): x1 | x2 ~ N(rho x2, 1 - rho^2), and vice versa."""
    x1, x2 = x0
    s = np.sqrt(1 - rho**2)
    out = np.empty((n_steps, 2))
    for t in range(n_steps):
        x1 = rho * x2 + s * rng.standard_normal()
        x2 = rho * x1 + s * rng.standard_normal()
        out[t] = x1, x2
    return out


def gibbs_normal_model(y: np.ndarray, mu0: float, kappa0: float, a0: float, b0: float,
                       n_steps: int, rng: np.random.Generator, sigma2_init: float = 1.0) -> np.ndarray:
    """Gibbs sampler for y_i ~ N(mu, sigma2), mu | sigma2 ~ N(mu0, sigma2 / kappa0), sigma2 ~ InvGamma(a0, b0).

    Full conditionals:
      mu | sigma2, y  ~ N((kappa0 mu0 + n ybar) / (kappa0 + n), sigma2 / (kappa0 + n))
      sigma2 | mu, y  ~ InvGamma(a0 + (n + 1) / 2, b0 + (kappa0 (mu - mu0)^2 + sum (y - mu)^2) / 2)
    Returns an array of shape (n_steps, 2) with columns (mu, sigma2).
    """
    y = np.asarray(y, float)
    n, ybar = y.size, y.mean()
    kn = kappa0 + n
    mn = (kappa0 * mu0 + n * ybar) / kn
    sigma2 = sigma2_init
    out = np.empty((n_steps, 2))
    for t in range(n_steps):
        mu = mn + np.sqrt(sigma2 / kn) * rng.standard_normal()
        rate = b0 + 0.5 * (kappa0 * (mu - mu0) ** 2 + np.sum((y - mu) ** 2))
        sigma2 = rate / rng.gamma(a0 + 0.5 * (n + 1))      # 1 / Gamma(shape, rate) = InvGamma(shape, rate)
        out[t] = mu, sigma2
    return out


def autocorrelation(x: np.ndarray, max_lag: int | None = None) -> np.ndarray:
    """Sample autocorrelation rho_0..rho_max_lag of a 1-D chain (biased estimator, via FFT)."""
    x = np.asarray(x, float) - np.mean(x)
    n = x.size
    size = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(x, size)
    acov = np.fft.irfft(f * np.conj(f), size)[:n] / n
    rho = acov / acov[0]
    return rho if max_lag is None else rho[: max_lag + 1]


def integrated_autocorr_time(x: np.ndarray) -> float:
    """tau = 1 + 2 sum_{t>=1} rho_t, truncated by Geyer's initial positive sequence."""
    rho = autocorrelation(x)
    tau = -1.0
    for k in range(0, rho.size // 2):
        pair = rho[2 * k] + rho[2 * k + 1]             # Gamma_k = rho_2k + rho_2k+1
        if pair <= 0:
            break
        tau += 2 * pair
    return float(max(tau, 1.0 / rho.size))


def effective_sample_size(x: np.ndarray) -> float:
    """ESS = N / tau for a single 1-D chain."""
    return float(np.size(x) / integrated_autocorr_time(x))


def split_rhat(chains: np.ndarray) -> float:
    """Split R-hat (Gelman et al. 2013) for chains of shape (m, n): about 1 when they agree."""
    chains = np.asarray(chains, float)
    half = chains.shape[1] // 2
    c = np.concatenate([chains[:, :half], chains[:, half:2 * half]], axis=0)
    m, n = c.shape
    means = c.mean(axis=1)
    B = n * means.var(ddof=1)
    W = c.var(axis=1, ddof=1).mean()
    var_plus = (n - 1) / n * W + B / n
    return float(np.sqrt(var_plus / W))
