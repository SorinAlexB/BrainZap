"""Reference solutions for the chapter 3.9 exercises.

Exercise 1 (Poisson MLE by hand). p(x | lam) = lam^x e^(-lam) / x!, so
l(lam) = (sum x_i) log lam - n lam - sum log(x_i!). l'(lam) = (sum x_i)/lam - n = 0
gives lam_hat = x_bar. l''(lam) = -(sum x_i)/lam^2 < 0, so it is a maximum
(when sum x_i > 0; if every x_i = 0 the likelihood e^(-n lam) is maximized at 0).

Exercise 2 (exponential MLE by hand). p(x | lam) = lam e^(-lam x) for x >= 0, so
l(lam) = n log lam - lam sum x_i, l'(lam) = n/lam - sum x_i = 0 gives lam_hat = 1/x_bar.

Exercise 3 (pseudo-counts). With prior Beta(a, b), a - 1 = m * r and b - 1 = m * (1 - r),
the MAP is (k + m r) / (n + m): a weighted average of k/n (weight n) and r (weight m).
As n grows with k/n fixed, m/(n + m) -> 0, so MAP -> MLE.

Exercise 4 (Laplace prior). log prior = -|mu|/s + const. The negative log posterior is
n (mu - x_bar)^2 / (2 sigma2) + |mu| / s + const. For mu > 0 the derivative is
n (mu - x_bar)/sigma2 + 1/s = 0, so mu = x_bar - sigma2/(n s), valid when that is > 0.
Symmetrically for mu < 0. Otherwise the minimum is the kink at 0. This is
soft-thresholding: an L1 penalty sets small estimates exactly to zero.
"""
from __future__ import annotations

import numpy as np


def poisson_mle(x) -> float:
    """MLE of the Poisson rate: the sample mean."""
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        raise ValueError("need at least one observation")
    return float(x.mean())


def exponential_mle(x) -> float:
    """MLE of the exponential rate lambda: 1 / sample mean."""
    x = np.asarray(x, dtype=float)
    if x.size == 0 or x.mean() <= 0:
        raise ValueError("need positive data")
    return float(1.0 / x.mean())


def smoothed_rate(k: float, n: float, prior_rate: float, prior_strength: float) -> float:
    """MAP click-through rate with m = prior_strength pseudo-views at rate r = prior_rate."""
    return float((k + prior_strength * prior_rate) / (n + prior_strength))


def laplace_prior_mean_map(x, sigma2: float, s: float) -> float:
    """MAP of a Gaussian mean (known sigma2) under a Laplace(0, s) prior: soft-thresholding."""
    x = np.asarray(x, dtype=float)
    n, xbar = x.size, x.mean()
    t = sigma2 / (n * s)
    return float(np.sign(xbar) * max(abs(xbar) - t, 0.0))


def logistic_map(X, y, tau2: float | None = None, lr: float = 0.1, steps: int = 20_000) -> np.ndarray:
    """Logistic regression weights by gradient ascent on the log-likelihood
    (plus a N(0, tau2 I) log-prior when tau2 is given). No intercept: add a column of ones."""
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    w = np.zeros(X.shape[1])
    n = len(y)
    for _ in range(steps):
        p = 1.0 / (1.0 + np.exp(-(X @ w)))
        grad = X.T @ (y - p)                      # gradient of the Bernoulli log-likelihood
        if tau2 is not None:
            grad -= w / tau2                         # gradient of the Gaussian log-prior
        w += lr * grad / n
    return w
