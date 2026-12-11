"""Reference solutions for the chapter 3.6 exercises.

Exercise 1 (by hand). L11 = sqrt(4) = 2, L21 = 2 / 2 = 1, L22 = sqrt(3 - 1^2) = sqrt(2).
det Sigma = (L11 L22)^2 = (2 sqrt 2)^2 = 8, which matches 4*3 - 2*2.

Exercise 4 (why no contradiction). The rule needs (X, Y) to be JOINTLY Gaussian.
Here X + Y equals 0 with probability 1/2, so it is not Gaussian, and a linear
combination of a jointly Gaussian vector would have to be.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats

from mvn_gaussian import cholesky, conditional, mahalanobis, sample_mvn, solve_lower

MU = np.array([170.0, 70.0])
SIGMA = np.array([[100.0, 72.0], [72.0, 144.0]])


def cholesky_by_hand() -> np.ndarray:
    """Exercise 1: the factor computed on paper."""
    return np.array([[2.0, 0.0], [1.0, math.sqrt(2.0)]])


def weight_over_90() -> tuple[float, float]:
    """Exercise 2: (P(W > 90), P(W > 90 | H = 190))."""
    marginal_p = stats.norm(MU[1], math.sqrt(SIGMA[1, 1])).sf(90)
    m, c = conditional(MU, SIGMA, [1], [0], np.array([190.0]))
    cond_p = stats.norm(m[0], math.sqrt(c[0, 0])).sf(90)
    return float(marginal_p), float(cond_p)


def radius_95(d: int) -> float:
    """Exercise 3: Mahalanobis radius containing 95% of a d-dimensional Gaussian."""
    return math.sqrt(stats.chi2.ppf(0.95, df=d))


def fraction_within(mu: np.ndarray, Sigma: np.ndarray, r: float, n: int, seed: int = 0) -> float:
    """Exercise 3: simulated fraction of samples within Mahalanobis distance r."""
    X = sample_mvn(mu, Sigma, n, seed=seed)
    return float(np.mean(mahalanobis(X, mu, Sigma) <= r))


def random_sign_pair(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Exercise 4: X ~ N(0, 1) and Y = S X with an independent random sign S."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    s = rng.choice([-1.0, 1.0], size=n)
    return x, s * x


def regression_vs_conditional(mu: np.ndarray, Sigma: np.ndarray, n: int, seed: int = 0):
    """Exercise 5: returns (K, intercept, conditional var) from theory and from a regression fit."""
    a, b = [0], [1, 2]
    S_ab, S_bb = Sigma[np.ix_(a, b)], Sigma[np.ix_(b, b)]
    K = np.linalg.solve(S_bb, S_ab.T).T[0]
    intercept = mu[0] - K @ mu[1:]
    _, cond_cov = conditional(mu, Sigma, a, b, mu[1:])
    X = sample_mvn(mu, Sigma, n, seed=seed)
    design = np.column_stack([np.ones(n), X[:, 1:]])
    coef, *_ = np.linalg.lstsq(design, X[:, 0], rcond=None)
    resid = X[:, 0] - design @ coef
    theory = (K, intercept, cond_cov[0, 0])
    fitted = (coef[1:], coef[0], resid.var(ddof=3))
    return theory, fitted


def whiten(X: np.ndarray) -> np.ndarray:
    """Exercise 6: rows mapped to L^{-1}(x - m), where L L^T is the sample covariance."""
    X = np.asarray(X, dtype=float)
    m = X.mean(axis=0)
    L = cholesky(np.cov(X, rowvar=False))
    return solve_lower(L, (X - m).T).T
