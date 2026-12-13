"""Reference solutions for the chapter 7.8 exercises.

Exercise 1. Target p(x) proportional to exp(-x^2 / 2), symmetric proposal.
From x = 0 to x' = 1.5: a = min(1, exp(-1.5^2 / 2) / exp(0)) = exp(-1.125) = 0.3247.
From x = 1.5 to x' = 0: the move is uphill, a = 1. Detailed balance check:
pi(0) q a(0 -> 1.5) = pi(0) q e^-1.125 = pi(1.5) q = pi(1.5) q a(1.5 -> 0),
because pi(1.5) / pi(0) = e^-1.125.

Exercise 2. Without the Hastings factor q(x) / q(x'), the independence
sampler accepts with min(1, p(x') / p(x)). Its kernel then satisfies detailed
balance with respect to p(x) q(x), not p(x):
p(x) q(x) q(x') min(1, p(x') / p(x)) = q(x) q(x') min(p(x), p(x')) is symmetric.
With p = Beta(9, 15) and q = Beta(3, 2) the uncorrected chain samples
Beta(9 + 2, 15 + 1) = Beta(11, 16), mean 11/27 = 0.407 instead of 0.375.

Exercise 4. Thinning by k keeps N/k draws whose autocorrelation is rho_{kt}.
For an AR(1)-like chain with rho_t = phi^t, the thinned ESS is
(N/k)(1 - phi^k)/(1 + phi^k), which is at most N(1 - phi)/(1 + phi) for every
k >= 1. Thinning saves memory and post-processing time, not information.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from mcmc_samplers import effective_sample_size


def mh_acceptance(log_p_current: float, log_p_proposal: float, log_q_forward: float = 0.0,
                  log_q_backward: float = 0.0) -> float:
    """Exercise 1: min(1, p(x') q(x | x') / (p(x) q(x' | x))) from logs.

    log_q_forward = log q(x' | x), log_q_backward = log q(x | x').
    """
    return float(min(1.0, np.exp(log_p_proposal + log_q_backward - log_p_current - log_q_forward)))


def independence_sampler(log_target: Callable[[float], float], log_q: Callable[[float], float],
                         sample_q: Callable[[np.random.Generator], float], x0: float, n_steps: int,
                         rng: np.random.Generator, hastings: bool = True) -> np.ndarray:
    """Exercise 2: MH with proposals x' ~ q drawn independently of the current state."""
    x, out = x0, np.empty(n_steps)
    for t in range(n_steps):
        xp = sample_q(rng)
        log_ratio = log_target(xp) - log_target(x)
        if hastings:
            log_ratio += log_q(x) - log_q(xp)
        if np.log(rng.uniform()) < log_ratio:
            x = xp
        out[t] = x
    return out


def gibbs_discrete(table: np.ndarray, n_steps: int, rng: np.random.Generator) -> np.ndarray:
    """Exercise 3: Gibbs sampling of (i, j) from a 2-D probability table p[i, j] > 0.

    Alternates i ~ p(i | j) (column j normalized) and j ~ p(j | i) (row i normalized).
    """
    table = np.asarray(table, float)
    i, j = 0, 0
    out = np.empty((n_steps, 2), dtype=int)
    for t in range(n_steps):
        col = table[:, j] / table[:, j].sum()
        i = int(rng.choice(table.shape[0], p=col))
        row = table[i] / table[i].sum()
        j = int(rng.choice(table.shape[1], p=row))
        out[t] = i, j
    return out


def thinned_ess(x: np.ndarray, k: int) -> float:
    """Exercise 4: effective sample size after keeping every k-th draw."""
    return effective_sample_size(np.asarray(x)[::k])


def leapfrog(q: np.ndarray, p: np.ndarray, grad_log_p: Callable[[np.ndarray], np.ndarray],
             eps: float, n_leap: int) -> tuple[np.ndarray, np.ndarray]:
    """Exercise 5: n_leap leapfrog steps for H(q, p) = -log p(q) + |p|^2 / 2."""
    q, p = q.copy(), p.copy()
    p = p + 0.5 * eps * grad_log_p(q)
    for step in range(n_leap):
        q = q + eps * p
        if step < n_leap - 1:
            p = p + eps * grad_log_p(q)
    p = p + 0.5 * eps * grad_log_p(q)
    return q, p


def hmc(log_p: Callable[[np.ndarray], float], grad_log_p: Callable[[np.ndarray], np.ndarray], x0,
        n_steps: int, eps: float, n_leap: int, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """Exercise 5: Hamiltonian Monte Carlo with unit mass; returns (chain, acceptance rate).

    Accept with min(1, exp(H(current) - H(proposal))). Leapfrog is reversible and
    volume preserving, so this is a valid Metropolis-Hastings step.
    """
    x = np.atleast_1d(np.asarray(x0, float))
    out = np.empty((n_steps, x.size))
    accepted = 0
    for t in range(n_steps):
        p0 = rng.standard_normal(x.size)
        xn, pn = leapfrog(x, p0, grad_log_p, eps, n_leap)
        h0 = -log_p(x) + 0.5 * p0 @ p0
        h1 = -log_p(xn) + 0.5 * pn @ pn
        if np.log(rng.uniform()) < h0 - h1:
            x = xn
            accepted += 1
        out[t] = x
    return out, accepted / n_steps
