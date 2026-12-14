"""Exponential families, sufficient statistics and conjugate updates (chapter 3.16).

Canonical form: p(x | theta) = h(x) exp(<theta, phi(x)> - A(theta)).
"""
from __future__ import annotations

import math
from itertools import product

import numpy as np
from scipy.special import gammaln


class ExpFamily:
    """A scalar-observation exponential family in canonical form."""

    name = "base"

    def suff_stat(self, x) -> np.ndarray:           # phi(x): shape (..., k)
        raise NotImplementedError

    def log_base(self, x) -> np.ndarray:            # log h(x)
        raise NotImplementedError

    def log_partition(self, theta) -> float:        # A(theta)
        raise NotImplementedError

    def mean_to_natural(self, m) -> np.ndarray:     # inverse of theta -> E[phi]
        raise NotImplementedError

    def log_pdf(self, x, theta) -> np.ndarray:
        theta = np.asarray(theta, dtype=float)
        return self.log_base(x) + self.suff_stat(x) @ theta - self.log_partition(theta)

    def grad_log_partition(self, theta, h: float = 1e-5) -> np.ndarray:
        """Central-difference gradient of A: equals E[phi(x)] under the model."""
        theta = np.asarray(theta, dtype=float)
        g = np.zeros_like(theta)
        for i in range(theta.size):
            e = np.zeros_like(theta)
            e[i] = h
            g[i] = (self.log_partition(theta + e) - self.log_partition(theta - e)) / (2 * h)
        return g

    def hess_log_partition(self, theta, h: float = 1e-4) -> np.ndarray:
        """Central-difference Hessian of A: equals Cov[phi(x)] under the model."""
        theta = np.asarray(theta, dtype=float)
        k = theta.size
        H = np.zeros((k, k))
        for i in range(k):
            e = np.zeros(k)
            e[i] = h
            H[i] = (self.grad_log_partition(theta + e) - self.grad_log_partition(theta - e)) / (2 * h)
        return (H + H.T) / 2

    def mle(self, x) -> np.ndarray:
        """Maximum likelihood by moment matching: grad A(theta) = mean of phi(x_i)."""
        return self.mean_to_natural(self.suff_stat(np.asarray(x)).mean(axis=0))


class Bernoulli(ExpFamily):
    name = "bernoulli"

    def suff_stat(self, x):
        return np.asarray(x, dtype=float)[..., None]

    def log_base(self, x):
        return np.zeros(np.shape(x))

    def log_partition(self, theta):
        return float(np.logaddexp(0.0, np.asarray(theta, dtype=float)[0]))

    def mean_to_natural(self, m):
        p = float(np.asarray(m)[0])
        return np.array([math.log(p / (1 - p))])


class Poisson(ExpFamily):
    name = "poisson"

    def suff_stat(self, x):
        return np.asarray(x, dtype=float)[..., None]

    def log_base(self, x):
        return -gammaln(np.asarray(x, dtype=float) + 1)

    def log_partition(self, theta):
        return float(math.exp(np.asarray(theta, dtype=float)[0]))

    def mean_to_natural(self, m):
        return np.array([math.log(float(np.asarray(m)[0]))])


class Gaussian1D(ExpFamily):
    """N(mu, sigma^2): phi = (x, x^2), theta = (mu / sigma^2, -1 / (2 sigma^2))."""

    name = "gaussian"

    def suff_stat(self, x):
        x = np.asarray(x, dtype=float)
        return np.stack([x, x**2], axis=-1)

    def log_base(self, x):
        return np.full(np.shape(x), -0.5 * math.log(2 * math.pi))

    def log_partition(self, theta):
        t1, t2 = np.asarray(theta, dtype=float)
        return float(-t1**2 / (4 * t2) - 0.5 * math.log(-2 * t2))

    def mean_to_natural(self, m):
        m1, m2 = np.asarray(m, dtype=float)
        var = m2 - m1**2
        return np.array([m1 / var, -1 / (2 * var)])

    @staticmethod
    def to_natural(mu: float, sigma2: float) -> np.ndarray:
        return np.array([mu / sigma2, -1 / (2 * sigma2)])

    @staticmethod
    def from_natural(theta) -> tuple[float, float]:
        t1, t2 = theta
        sigma2 = -1 / (2 * t2)
        return float(t1 * sigma2), float(sigma2)


class Categorical(ExpFamily):
    """K categories coded 0..K-1; minimal form with theta_k = log(p_k / p_{K-1}) for k < K-1."""

    name = "categorical"

    def __init__(self, K: int):
        self.K = K

    def suff_stat(self, x):
        x = np.asarray(x, dtype=int)
        return np.eye(self.K)[x][..., : self.K - 1]

    def log_base(self, x):
        return np.zeros(np.shape(x))

    def log_partition(self, theta):
        return float(np.log1p(np.exp(np.asarray(theta, dtype=float)).sum()))

    def mean_to_natural(self, m):
        m = np.asarray(m, dtype=float)
        return np.log(m / (1 - m.sum()))


def sufficient_statistic_check(n: int, t: int, p_values) -> list[float]:
    """P(sequence | sum = t) for the all-ones-first sequence, for iid Bernoulli(p): equals 1 / C(n, t) for every p."""
    out = []
    for p in p_values:
        seqs = [s for s in product([0, 1], repeat=n) if sum(s) == t]
        probs = np.array([p ** sum(s) * (1 - p) ** (n - sum(s)) for s in seqs])
        target = tuple([1] * t + [0] * (n - t))
        out.append(float(probs[seqs.index(target)] / probs.sum()))
    return out


# ---- conjugate updates: every one is "add the sufficient statistics to the prior's pseudo-counts" ----

def beta_bernoulli(a: float, b: float, data) -> tuple[float, float]:
    x = np.asarray(data)
    return a + float(x.sum()), b + float(len(x) - x.sum())


def gamma_poisson(alpha: float, beta: float, data) -> tuple[float, float]:
    """Gamma(shape alpha, rate beta) prior on the Poisson rate."""
    x = np.asarray(data)
    return alpha + float(x.sum()), beta + len(x)


def gamma_exponential(alpha: float, beta: float, data) -> tuple[float, float]:
    """Gamma(shape alpha, rate beta) prior on the Exponential rate."""
    x = np.asarray(data)
    return alpha + len(x), beta + float(x.sum())


def normal_normal(mu0: float, tau2: float, sigma2: float, data) -> tuple[float, float]:
    """Prior N(mu0, tau2) on the mean of N(mu, sigma2) with known variance sigma2."""
    x = np.asarray(data, dtype=float)
    prec = 1 / tau2 + len(x) / sigma2
    mean = (mu0 / tau2 + x.sum() / sigma2) / prec
    return float(mean), float(1 / prec)


def inverse_gamma_normal_variance(alpha: float, beta: float, mean: float, data) -> tuple[float, float]:
    """InvGamma(alpha, beta) prior on the variance of N(mean, variance) with known mean."""
    x = np.asarray(data, dtype=float)
    return alpha + len(x) / 2, beta + 0.5 * float(((x - mean) ** 2).sum())


def dirichlet_categorical(alpha, data, K: int) -> np.ndarray:
    counts = np.bincount(np.asarray(data, dtype=int), minlength=K)
    return np.asarray(alpha, dtype=float) + counts


def inverse_wishart_normal(Psi, nu: float, mean, data) -> tuple[np.ndarray, float]:
    """InvWishart(Psi, nu) prior on the covariance of N(mean, Sigma) with known mean."""
    x = np.asarray(data, dtype=float) - np.asarray(mean, dtype=float)
    return np.asarray(Psi, dtype=float) + x.T @ x, nu + len(x)


def gamma_poisson_predictive(alpha: float, beta: float, k: int) -> float:
    """Posterior predictive P(next count = k) under a Gamma(alpha, beta) prior: a negative binomial."""
    p = beta / (1 + beta)
    return float(math.exp(gammaln(k + alpha) - gammaln(alpha) - gammaln(k + 1) + alpha * math.log(p) + k * math.log(1 - p)))
