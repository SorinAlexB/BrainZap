"""Reference solutions for the chapter 3.16 exercises.

Exercise 1. lambda exp(-lambda x) = exp(theta x - A(theta)) with theta = -lambda, phi(x) = x,
h(x) = 1 on x >= 0 and A(theta) = -log(-theta), valid for theta < 0.

Exercise 2. log p(x | lam) = sum(x) log lam - N lam - sum(log x_i!). With equal sums and equal N
the lam-dependent terms cancel and only the factorial terms remain.

Exercise 3. A(theta) = exp(theta), so A' = A'' = exp(theta) = lambda: the mean and the variance of
a Poisson are equal.

Exercise 4. The posterior is Gamma(alpha + S, beta + N). Integrating the Poisson pmf against it
gives a negative binomial with n = alpha + S and success probability (beta + N) / (beta + N + 1).

Exercise 5. The log-likelihood is concave, so Newton's method converges quickly from zero.
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.special import gammaln


def exponential_log_pdf(x, theta):
    x = np.asarray(x, dtype=float)
    return theta * x + np.log(-theta) * (x >= 0) + np.where(x >= 0, 0.0, -np.inf)


def poisson_loglik_ratio(x, y, lam: float) -> float:
    x, y = np.asarray(x), np.asarray(y)
    return float(stats.poisson.logpmf(x, lam).sum() - stats.poisson.logpmf(y, lam).sum())


def poisson_A_derivatives(theta: float) -> tuple[float, float]:
    return float(np.exp(theta)), float(np.exp(theta))


def predictive_pmf(alpha: float, beta: float, data, k: int) -> float:
    data = np.asarray(data)
    a, b = alpha + data.sum(), beta + len(data)
    log_p = (gammaln(a + k) - gammaln(a) - gammaln(k + 1)
             + a * np.log(b / (b + 1)) - k * np.log(b + 1))
    return float(np.exp(log_p))


def poisson_regression_newton(X, y, iters: int = 12):
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        mu = np.exp(X @ w)
        w = w - np.linalg.solve(X.T @ (mu[:, None] * X), X.T @ (mu - y))
    return w
