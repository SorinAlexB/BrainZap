"""Reference solutions for the chapter 7.10 exercises.

Exercise 1. The posterior mean is (Phi^T Phi + (sigma2 / tau2) I)^-1 Phi^T y, so lam = sigma2 / tau2
and tau2 = sigma2 / lam.

Exercise 2. Precision 1/tau2 + phi^2 / sigma2 = 1 + 4 / 0.5 = 9, so the variance is 1/9. The mean is
(phi y / sigma2) / 9 = (2 * 3 / 0.5) / 9 = 12 / 9 = 4/3.

Exercise 3. Normalize exp(log prior + log likelihood) on a grid and take weighted moments.

Exercise 4. The predictive variance is phi^T S_N phi + sigma2 and phi^T S_N phi >= 0. Adding a data
point adds sigma^-2 phi phi^T (positive semidefinite) to the precision, so S_N can only shrink in the
Loewner order, and phi^T S_N phi cannot increase.

Exercise 5. With sigma2 fixed, only lam moves; the fixed point is lam = gamma / (m_N . m_N) with
gamma = sum_i eig_i / (lam + eig_i) over the eigenvalues of Phi^T Phi / sigma2.
"""
from __future__ import annotations

import numpy as np

from bayes_linreg import log_evidence, posterior


def prior_variance_for_ridge(lam: float, sigma2: float) -> float:
    return sigma2 / lam


def scalar_posterior(phi: float, y: float, tau2: float, sigma2: float) -> tuple[float, float]:
    prec = 1 / tau2 + phi**2 / sigma2
    return float(phi * y / sigma2 / prec), float(1 / prec)


def grid_posterior_moments(Phi, y, sigma2: float, tau2: float, half_width: float = 4.0, num: int = 401):
    g = np.linspace(-half_width, half_width, num)
    W1, W2 = np.meshgrid(g, g, indexing="ij")
    W = np.stack([W1.ravel(), W2.ravel()], axis=1)
    resid = np.asarray(y)[None, :] - W @ np.asarray(Phi).T
    logp = -0.5 * (resid**2).sum(axis=1) / sigma2 - 0.5 * (W**2).sum(axis=1) / tau2
    w = np.exp(logp - logp.max())
    w /= w.sum()
    mean = w @ W
    cov = (W - mean).T @ ((W - mean) * w[:, None])
    return mean, cov


def variance_after_extra_point(Phi, phi_new, phis, tau2: float, sigma2: float):
    p = np.asarray(Phi).shape[1]
    before = posterior(Phi, np.zeros(len(Phi)), np.zeros(p), tau2 * np.eye(p), sigma2)[1]
    Phi2 = np.vstack([Phi, phi_new])
    after = posterior(Phi2, np.zeros(len(Phi2)), np.zeros(p), tau2 * np.eye(p), sigma2)[1]
    phis = np.asarray(phis)
    return float(phis @ before @ phis), float(phis @ after @ phis)


def best_prior_precision(Phi, y, sigma2: float, lams) -> float:
    p = np.asarray(Phi).shape[1]
    scores = [log_evidence(Phi, y, np.zeros(p), np.eye(p) / lam, sigma2) for lam in lams]
    return float(np.asarray(lams)[int(np.argmax(scores))])
