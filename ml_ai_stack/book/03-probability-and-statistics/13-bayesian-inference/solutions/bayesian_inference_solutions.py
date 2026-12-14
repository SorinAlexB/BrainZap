"""Reference solutions for the chapter 3.13 exercises.

Exercise 1. Beta(1, 1) prior, 3 successes in 3: posterior Beta(4, 1), mean 4/5 = 0.8,
mode 1 (at the boundary, so the MAP formula with a, b > 1 does not apply). The
probability the next trial succeeds is the posterior mean 0.8 = (k + 1)/(n + 2):
Laplace's rule of succession.

Exercise 2. Gamma(alpha, beta) prior on a Poisson rate lam (density proportional to
lam^(alpha - 1) e^(-beta lam)). The likelihood of counts x_1..x_n is proportional to
lam^(sum x) e^(-n lam). The product is lam^(alpha + sum x - 1) e^(-(beta + n) lam),
so the posterior is Gamma(alpha + sum x, beta + n), with mean (alpha + sum x)/(beta + n).

Exercise 3. Prior mu ~ N(mu0, tau2), data x_i ~ N(mu, sigma2) with sigma2 known.
The log-posterior is quadratic in mu, so the posterior is normal with
precision 1/tau_n^2 = 1/tau2 + n/sigma2 and mean
mu_n = tau_n^2 (mu0/tau2 + n x_bar/sigma2). Its mode equals its mean, which is
the MAP estimate of chapter 3.9.
"""
from __future__ import annotations

import numpy as np
from scipy import optimize, stats


def rule_of_succession(k: int, n: int) -> float:
    """P(next trial succeeds) after k of n, with a uniform prior: (k + 1) / (n + 2)."""
    return (k + 1) / (n + 2)


def gamma_poisson_update(alpha: float, beta: float, counts) -> tuple[float, float]:
    """Gamma(alpha, rate beta) prior on a Poisson rate -> Gamma(alpha + sum x, beta + n)."""
    counts = np.asarray(counts)
    return float(alpha + counts.sum()), float(beta + counts.size)


def normal_known_var_update(x, sigma2: float, mu0: float, tau2: float) -> tuple[float, float]:
    """Posterior (mean, variance) of a normal mean with known data variance and N(mu0, tau2) prior."""
    x = np.asarray(x, dtype=float)
    precision = 1 / tau2 + x.size / sigma2
    var = 1 / precision
    return float(var * (mu0 / tau2 + x.sum() / sigma2)), float(var)


def beta_hpd(a: float, b: float, level: float = 0.95) -> tuple[float, float]:
    """Narrowest interval holding `level` of a unimodal Beta(a, b): choose the lower
    tail probability t in [0, 1 - level] that minimizes ppf(t + level) - ppf(t)."""
    width = lambda t: stats.beta.ppf(t + level, a, b) - stats.beta.ppf(t, a, b)
    res = optimize.minimize_scalar(width, bounds=(0, 1 - level), method="bounded",
                                   options={"xatol": 1e-10})
    t = res.x
    return float(stats.beta.ppf(t, a, b)), float(stats.beta.ppf(t + level, a, b))


def prob_b_beats_a_grid(a_post, b_post, n_grid: int = 20_000) -> float:
    """P(p_B > p_A) = integral of f_B(p) * F_A(p) dp, computed on a fine grid (midpoint rule)."""
    p = (np.arange(n_grid) + 0.5) / n_grid
    return float(np.sum(stats.beta.pdf(p, *b_post) * stats.beta.cdf(p, *a_post)) / n_grid)
