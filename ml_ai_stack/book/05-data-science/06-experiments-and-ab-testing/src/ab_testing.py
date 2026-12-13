"""Chapter 5.6: designing and analyzing A/B tests from scratch.

Uses only NumPy and the standard normal distribution from scipy.stats.norm, so
that each formula is visible. The tests compare with statsmodels and scipy.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm


def sample_size_two_proportions(p1: float, p2: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Users per group for a two-sided two-proportion z-test to detect p1 -> p2.

    n = (z_{1-alpha/2} + z_{power})^2 * (p1(1-p1) + p2(1-p2)) / (p2 - p1)^2, rounded up.
    """
    z_a, z_b = norm.ppf(1 - alpha / 2), norm.ppf(power)
    var = p1 * (1 - p1) + p2 * (1 - p2)
    return math.ceil((z_a + z_b) ** 2 * var / (p2 - p1) ** 2)


def power_two_proportions(p1: float, p2: float, n: int, alpha: float = 0.05) -> float:
    """Approximate power of the two-sided test with n users per group (normal approximation)."""
    se = math.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / n)
    z_a = norm.ppf(1 - alpha / 2)
    shift = abs(p2 - p1) / se
    return float(norm.cdf(shift - z_a) + norm.cdf(-shift - z_a))


def two_proportion_ztest(x1: int, n1: int, x2: int, n2: int) -> tuple[float, float]:
    """Pooled two-proportion z-test of H0: p1 = p2. Returns (z, two-sided p-value); z > 0 if group 2 is higher."""
    p_pool = (x1 + x2) / (n1 + n2)
    se = math.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
    z = (x2 / n2 - x1 / n1) / se
    return z, float(2 * norm.sf(abs(z)))


def diff_ci(x1: int, n1: int, x2: int, n2: int, level: float = 0.95) -> tuple[float, float]:
    """Wald confidence interval for p2 - p1 with the unpooled standard error."""
    p1, p2 = x1 / n1, x2 / n2
    se = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    z = norm.ppf(0.5 + level / 2)
    return p2 - p1 - z * se, p2 - p1 + z * se


def welch_t(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Welch's t-test for a difference in means. Returns (t, degrees of freedom, two-sided p-value)."""
    from scipy.stats import t as t_dist

    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    va, vb = a.var(ddof=1) / a.size, b.var(ddof=1) / b.size
    t = (b.mean() - a.mean()) / math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (a.size - 1) + vb ** 2 / (b.size - 1))
    return t, df, float(2 * t_dist.sf(abs(t), df))


def srm_pvalue(n_a: int, n_b: int, share_a: float = 0.5) -> float:
    """Sample ratio mismatch check: chi-square goodness-of-fit p-value (1 degree of freedom)."""
    from scipy.stats import chi2

    total = n_a + n_b
    exp_a, exp_b = total * share_a, total * (1 - share_a)
    stat = (n_a - exp_a) ** 2 / exp_a + (n_b - exp_b) ** 2 / exp_b
    return float(chi2.sf(stat, df=1))


def simulate_peeking(p: float = 0.10, users_per_day: int = 200, days: int = 20, n_sims: int = 2000,
                     alpha: float = 0.05, seed: int = 0) -> dict[str, float]:
    """A/A tests (no true difference). Compare the false positive rate of
    (a) one test at the end, and (b) testing after every day and stopping at the first p < alpha.
    """
    rng = np.random.default_rng(seed)
    xa = rng.binomial(users_per_day, p, size=(n_sims, days)).cumsum(axis=1)
    xb = rng.binomial(users_per_day, p, size=(n_sims, days)).cumsum(axis=1)
    n = users_per_day * np.arange(1, days + 1)
    pooled = (xa + xb) / (2 * n)
    se = np.sqrt(pooled * (1 - pooled) * 2 / n)
    z = np.divide(xb / n - xa / n, se, out=np.zeros_like(se), where=se > 0)
    reject = np.abs(z) > norm.ppf(1 - alpha / 2)
    return {"fixed_horizon": float(reject[:, -1].mean()), "peek_every_day": float(reject.any(axis=1).mean())}


def cuped(y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, float]:
    """CUPED adjustment: y - theta (x - mean x) with theta = cov(x, y) / var(x). Returns (adjusted y, theta).

    x must be measured before the experiment (so the treatment cannot affect it).
    In an experiment, compute theta on the pooled data of both groups.
    """
    y, x = np.asarray(y, dtype=float), np.asarray(x, dtype=float)
    theta = float(np.cov(x, y)[0, 1] / np.var(x, ddof=1))
    return y - theta * (x - x.mean()), theta
