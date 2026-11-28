"""Maximum likelihood and maximum a posteriori estimators from chapter 3.9."""
from __future__ import annotations

import numpy as np


def bernoulli_log_likelihood(p: float, x) -> float:
    """Log-likelihood of 0/1 data x under Bernoulli(p). Returns -inf outside (0, 1)
    unless the data make the boundary value possible."""
    x = np.asarray(x)
    k, n = int(x.sum()), x.size
    if p <= 0.0:
        return 0.0 if k == 0 else -np.inf
    if p >= 1.0:
        return 0.0 if k == n else -np.inf
    return float(k * np.log(p) + (n - k) * np.log(1 - p))


def bernoulli_mle(x) -> float:
    """MLE of p for 0/1 data: the fraction of ones, k / n."""
    x = np.asarray(x)
    if x.size == 0:
        raise ValueError("need at least one observation")
    return float(x.mean())


def bernoulli_map(x, a: float, b: float) -> float:
    """MAP estimate of p with a Beta(a, b) prior, a, b > 1: (k + a - 1) / (n + a + b - 2)."""
    if a <= 1 or b <= 1:
        raise ValueError("this closed form needs a > 1 and b > 1 (an interior mode)")
    x = np.asarray(x)
    k, n = x.sum(), x.size
    return float((k + a - 1) / (n + a + b - 2))


def gaussian_log_likelihood(mu: float, sigma2: float, x) -> float:
    """Log-likelihood of data x under N(mu, sigma2)."""
    x = np.asarray(x, dtype=float)
    n = x.size
    return float(-0.5 * n * np.log(2 * np.pi * sigma2) - ((x - mu) ** 2).sum() / (2 * sigma2))


def gaussian_mle(x) -> tuple[float, float]:
    """MLE (mu, sigma2) of a Gaussian: the sample mean and the variance with divisor n."""
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        raise ValueError("need at least one observation")
    mu = x.mean()
    return float(mu), float(((x - mu) ** 2).mean())


def gaussian_mean_map(x, sigma2: float, mu0: float, tau2: float) -> float:
    """MAP of a Gaussian mean with known variance sigma2 and prior N(mu0, tau2).

    It is the precision-weighted average of the sample mean and the prior mean.
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    data_precision, prior_precision = n / sigma2, 1 / tau2
    xbar = x.mean() if n else 0.0
    return float((data_precision * xbar + prior_precision * mu0) / (data_precision + prior_precision))


def linreg_mle(X, y) -> np.ndarray:
    """MLE of w in y = X w + Gaussian noise: ordinary least squares."""
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    return np.linalg.solve(X.T @ X, X.T @ y)


def linreg_map(X, y, sigma2: float, tau2: float) -> np.ndarray:
    """MAP of w with noise variance sigma2 and prior w ~ N(0, tau2 I): ridge with lambda = sigma2 / tau2."""
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    lam = sigma2 / tau2
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)


def golden_section_max(f, lo: float, hi: float, tol: float = 1e-10) -> float:
    """Maximize a unimodal function f on [lo, hi] by golden-section search."""
    g = (np.sqrt(5) - 1) / 2
    a, b = lo, hi
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    while b - a > tol:
        if fc > fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = f(d)
    return (a + b) / 2
