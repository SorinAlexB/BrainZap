"""Bayesian updating: Beta-Binomial conjugacy, grid approximation and credible intervals (chapter 3.13)."""
from __future__ import annotations

import numpy as np
from scipy import stats


def beta_binomial_update(a: float, b: float, k: int, n: int) -> tuple[float, float]:
    """Prior Beta(a, b), data k successes in n trials -> posterior Beta(a + k, b + n - k)."""
    if not 0 <= k <= n:
        raise ValueError("need 0 <= k <= n")
    return a + k, b + n - k


def beta_summary(a: float, b: float, level: float = 0.95) -> dict:
    """Mean, mode (if interior), sd and equal-tailed credible interval of Beta(a, b)."""
    mean = a / (a + b)
    var = a * b / ((a + b) ** 2 * (a + b + 1))
    mode = (a - 1) / (a + b - 2) if a > 1 and b > 1 else None
    tail = (1 - level) / 2
    lo, hi = stats.beta.ppf([tail, 1 - tail], a, b)
    return {"mean": mean, "mode": mode, "sd": float(np.sqrt(var)), "interval": (float(lo), float(hi))}


def grid_posterior(grid, log_prior, log_likelihood) -> np.ndarray:
    """Posterior probabilities on an evenly spaced grid of parameter values.

    log_prior(grid) and log_likelihood(grid) are evaluated on the whole grid;
    the result sums to 1. Subtracting the maximum before exponentiating avoids underflow.
    """
    grid = np.asarray(grid, dtype=float)
    log_post = log_prior(grid) + log_likelihood(grid)
    w = np.exp(log_post - np.max(log_post))
    return w / w.sum()


def grid_mean(grid, post) -> float:
    return float(np.sum(np.asarray(grid) * post))


def grid_quantile(grid, post, q: float) -> float:
    """Smallest grid value whose cumulative posterior probability reaches q."""
    cdf = np.cumsum(post)
    return float(np.asarray(grid)[np.searchsorted(cdf, q)])


def equal_tailed_interval(grid, post, level: float = 0.95) -> tuple[float, float]:
    tail = (1 - level) / 2
    return grid_quantile(grid, post, tail), grid_quantile(grid, post, 1 - tail)


def hpd_interval(samples, level: float = 0.95) -> tuple[float, float]:
    """Highest posterior density interval from samples: the narrowest interval holding `level` of them."""
    s = np.sort(np.asarray(samples, dtype=float))
    m = int(np.ceil(level * s.size))
    widths = s[m - 1:] - s[:s.size - m + 1]
    i = int(np.argmin(widths))
    return float(s[i]), float(s[i + m - 1])


def prob_b_beats_a(a_post: tuple[float, float], b_post: tuple[float, float],
                   n_samples: int = 200_000, seed: int = 0) -> float:
    """Monte Carlo estimate of P(p_B > p_A) for independent Beta posteriors."""
    rng = np.random.default_rng(seed)
    pa = rng.beta(*a_post, size=n_samples)
    pb = rng.beta(*b_post, size=n_samples)
    return float((pb > pa).mean())


def posterior_predictive_next(a: float, b: float) -> float:
    """P(next trial is a success) under a Beta(a, b) posterior: its mean, a / (a + b)."""
    return a / (a + b)


def log_evidence_beta(a: float, b: float, k: int, n: int) -> float:
    """log p(sequence with k successes in n | Beta(a, b) prior): log B(a + k, b + n - k) - log B(a, b)."""
    from scipy.special import betaln
    return float(betaln(a + k, b + n - k) - betaln(a, b))


def log_evidence_fair(k: int, n: int) -> float:
    """log p(sequence | p = 1/2) = n log(1/2); the count k does not matter for a fixed sequence."""
    return float(n * np.log(0.5))


def bayes_factor(log_ev_1: float, log_ev_0: float) -> float:
    """BF_10 = p(D | M1) / p(D | M0)."""
    return float(np.exp(log_ev_1 - log_ev_0))


def posterior_model_probs(log_evidences, prior_probs=None) -> np.ndarray:
    """p(M_k | D) proportional to p(D | M_k) p(M_k), computed in log space."""
    from scipy.special import logsumexp
    le = np.asarray(log_evidences, dtype=float)
    lp = np.log(np.full(len(le), 1 / len(le)) if prior_probs is None else np.asarray(prior_probs, dtype=float))
    s = le + lp
    return np.exp(s - logsumexp(s))


def log_evidence_window(k: int, n: int, width: float, num: int = 200001) -> float:
    """Evidence when p ~ Uniform(1/2 - width, 1/2 + width), by numerical integration on a grid."""
    from scipy.special import logsumexp
    lo, hi = max(1e-9, 0.5 - width), min(1 - 1e-9, 0.5 + width)
    g = np.linspace(lo, hi, num)
    ll = k * np.log(g) + (n - k) * np.log1p(-g)
    dx = g[1] - g[0]
    return float(logsumexp(ll) + np.log(dx) - np.log(hi - lo))


def bic_log_evidence(k: int, n: int) -> float:
    """-BIC / 2 for a Bernoulli model with one free parameter: log L_hat - (1/2) log n."""
    p = min(max(k / n, 1e-12), 1 - 1e-12)
    return float(k * np.log(p) + (n - k) * np.log1p(-p) - 0.5 * np.log(n))


def laplace_log_evidence_bernoulli(k: int, n: int) -> float:
    """Laplace approximation to the log-evidence under a flat Beta(1, 1) prior on p.

    log p(D) is approximately log p(D | p_hat) + log prior(p_hat) + (1/2) log(2 pi) - (1/2) log H,
    with H = n / (p_hat (1 - p_hat)) the curvature of -log posterior at the mode p_hat = k / n.
    """
    p = k / n
    ll = k * np.log(p) + (n - k) * np.log1p(-p)
    H = n / (p * (1 - p))
    return float(ll + 0.5 * np.log(2 * np.pi) - 0.5 * np.log(H))
