"""Variational inference from scratch: ELBO, mean-field CAVI, reparameterization gradients.

Notation follows chapter 7.9. Precisions are used throughout (tau = 1 / sigma^2).
References: Bishop (2006) sections 10.1-10.2; Kingma and Welling (2014); Blei et al. (2017).
"""
from __future__ import annotations

import numpy as np
from scipy.special import digamma, gammaln

# ----------------------------------------------------------------------------------------
# Normal model with unknown mean and precision (conjugate, so the exact posterior is known)
#   y_i | mu, tau ~ N(mu, 1/tau),  mu | tau ~ N(mu0, 1/(lam0 tau)),  tau ~ Gamma(a0, rate b0)
# ----------------------------------------------------------------------------------------


def exact_normal_gamma(y, mu0: float, lam0: float, a0: float, b0: float) -> dict[str, float]:
    """Exact posterior mu | tau, y ~ N(mn, 1/(lamn tau)), tau | y ~ Gamma(an, rate bn)."""
    y = np.asarray(y, float)
    n, ybar = y.size, y.mean()
    lamn = lam0 + n
    mn = (lam0 * mu0 + n * ybar) / lamn
    an = a0 + n / 2
    bn = b0 + 0.5 * np.sum((y - ybar) ** 2) + 0.5 * lam0 * n * (ybar - mu0) ** 2 / lamn
    return {"mn": float(mn), "lamn": float(lamn), "an": float(an), "bn": float(bn)}


def log_evidence_normal_gamma(y, mu0: float, lam0: float, a0: float, b0: float) -> float:
    """Exact log p(y) for the model above (ratio of normalizing constants)."""
    y = np.asarray(y, float)
    p = exact_normal_gamma(y, mu0, lam0, a0, b0)
    return float(gammaln(p["an"]) - gammaln(a0) + a0 * np.log(b0) - p["an"] * np.log(p["bn"])
                 + 0.5 * (np.log(lam0) - np.log(p["lamn"])) - 0.5 * y.size * np.log(2 * np.pi))


def elbo_normal_gamma(y, q: dict[str, float], mu0: float, lam0: float, a0: float, b0: float) -> float:
    """ELBO of q(mu) q(tau) = N(m, 1/lam) Gamma(a, rate b); q holds keys m, lam, a, b."""
    y = np.asarray(y, float)
    n = y.size
    m, lam, a, b = q["m"], q["lam"], q["a"], q["b"]
    e_tau, e_logtau = a / b, digamma(a) - np.log(b)
    e_sq = np.sum((y - m) ** 2) + n / lam                      # E[sum (y_i - mu)^2]
    e_prior_sq = (m - mu0) ** 2 + 1 / lam                      # E[(mu - mu0)^2]
    e_log_lik = 0.5 * n * (e_logtau - np.log(2 * np.pi)) - 0.5 * e_tau * e_sq
    e_log_mu = 0.5 * (np.log(lam0) + e_logtau - np.log(2 * np.pi)) - 0.5 * lam0 * e_tau * e_prior_sq
    e_log_tau = a0 * np.log(b0) - gammaln(a0) + (a0 - 1) * e_logtau - b0 * e_tau
    h_mu = 0.5 * (1 + np.log(2 * np.pi) - np.log(lam))
    h_tau = a - np.log(b) + gammaln(a) + (1 - a) * digamma(a)
    return float(e_log_lik + e_log_mu + e_log_tau + h_mu + h_tau)


def cavi_normal_gamma(y, mu0: float, lam0: float, a0: float, b0: float, n_iter: int = 20,
                      b_init: float = 1.0) -> tuple[dict[str, float], list[float]]:
    """Coordinate ascent on q(mu) q(tau). Returns the final q and the ELBO after every sweep."""
    y = np.asarray(y, float)
    n = y.size
    m = (lam0 * mu0 + n * y.mean()) / (lam0 + n)               # does not depend on q(tau)
    a = a0 + 0.5 * (n + 1)                                     # does not depend on q(mu)
    b = b_init
    history = []
    for _ in range(n_iter):
        lam = (lam0 + n) * a / b                               # update q(mu) given E[tau]
        b = b0 + 0.5 * (np.sum((y - m) ** 2) + n / lam + lam0 * ((m - mu0) ** 2 + 1 / lam))
        q = {"m": float(m), "lam": float(lam), "a": float(a), "b": float(b)}
        history.append(elbo_normal_gamma(y, q, mu0, lam0, a0, b0))
    return q, history


# ----------------------------------------------------------------------------------------
# Mean-field CAVI for a correlated Gaussian target
# ----------------------------------------------------------------------------------------


def cavi_gaussian(mu: np.ndarray, precision: np.ndarray, n_iter: int = 50,
                  m_init: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Fully factorized q = prod_i N(m_i, 1/Lambda_ii) for the target N(mu, Lambda^-1).

    Update: m_i <- mu_i - (1/Lambda_ii) sum_{j != i} Lambda_ij (m_j - mu_j).
    Returns (m, variances).
    """
    mu = np.asarray(mu, float)
    L = np.asarray(precision, float)
    m = np.zeros_like(mu) if m_init is None else np.asarray(m_init, float).copy()
    for _ in range(n_iter):
        for i in range(mu.size):
            off = L[i] @ (m - mu) - L[i, i] * (m[i] - mu[i])
            m[i] = mu[i] - off / L[i, i]
    return m, 1.0 / np.diag(L)


# ----------------------------------------------------------------------------------------
# KL divergences on a grid, to see which direction does what
# ----------------------------------------------------------------------------------------


def normal_pdf(x: np.ndarray, m: float, s: float) -> np.ndarray:
    return np.exp(-0.5 * ((x - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))


def kl_grid(p: np.ndarray, q: np.ndarray, dx: float) -> float:
    """KL(p || q) = integral p log(p/q) on a uniform grid; terms with p = 0 contribute 0."""
    mask = p > 1e-300
    return float(np.sum(p[mask] * (np.log(p[mask]) - np.log(np.maximum(q[mask], 1e-300)))) * dx)


# ----------------------------------------------------------------------------------------
# Reparameterization gradients: Bayesian linear regression with q = N(m, diag(s^2))
#   y = X w + noise (variance sigma2), prior w ~ N(0, I / alpha)
# ----------------------------------------------------------------------------------------


def exact_blr_posterior(X: np.ndarray, y: np.ndarray, sigma2: float, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact posterior N(mean, cov) of the weights."""
    prec = alpha * np.eye(X.shape[1]) + X.T @ X / sigma2
    cov = np.linalg.inv(prec)
    return cov @ X.T @ y / sigma2, cov


def grad_log_joint(w: np.ndarray, X: np.ndarray, y: np.ndarray, sigma2: float, alpha: float) -> np.ndarray:
    """Gradient of log p(y, w) with respect to w; w has shape (n_samples, d)."""
    return (y[None, :] - w @ X.T) @ X / sigma2 - alpha * w


def reparam_elbo_grad(m: np.ndarray, log_s: np.ndarray, eps: np.ndarray, X, y, sigma2: float,
                      alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Monte Carlo gradient of the ELBO with w = m + s * eps, eps ~ N(0, I) of shape (S, d).

    d ELBO / d m     = mean_s grad_w log p(y, w_s)
    d ELBO / d log s = mean_s (grad_w log p(y, w_s) * eps_s * s) + 1     (entropy gives +1)
    """
    s = np.exp(log_s)
    g = grad_log_joint(m[None, :] + s[None, :] * eps, X, y, sigma2, alpha)
    return g.mean(axis=0), (g * eps).mean(axis=0) * s + 1.0


def fit_meanfield_reparam(X, y, sigma2: float, alpha: float, n_steps: int, lr: float, n_samples: int,
                          rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Adam ascent (cosine-decayed step size) on the ELBO over (m, log s). Returns (m, s)."""
    d = X.shape[1]
    params = np.zeros(2 * d)
    mom, var = np.zeros_like(params), np.zeros_like(params)
    b1, b2 = 0.9, 0.999
    for t in range(1, n_steps + 1):
        eps = rng.standard_normal((n_samples, d))
        gm, gs = reparam_elbo_grad(params[:d], params[d:], eps, X, y, sigma2, alpha)
        g = np.concatenate([gm, gs])
        mom = b1 * mom + (1 - b1) * g
        var = b2 * var + (1 - b2) * g * g
        step = lr * 0.5 * (1 + np.cos(np.pi * t / n_steps))     # cosine decay: noise shrinks near the end
        params += step * (mom / (1 - b1**t)) / (np.sqrt(var / (1 - b2**t)) + 1e-8)
    return params[:d], np.exp(params[d:])


def score_function_grad_mean(f, m: float, s: float, n: int, rng: np.random.Generator) -> float:
    """REINFORCE estimate of d/dm E_{w ~ N(m, s^2)}[f(w)] = mean f(w) (w - m) / s^2."""
    w = m + s * rng.standard_normal(n)
    return float(np.mean(f(w) * (w - m) / s**2))


def reparam_grad_mean(df, m: float, s: float, n: int, rng: np.random.Generator) -> float:
    """Reparameterization estimate of d/dm E[f(w)] = mean f'(w), with f' given as `df`."""
    w = m + s * rng.standard_normal(n)
    return float(np.mean(df(w)))
