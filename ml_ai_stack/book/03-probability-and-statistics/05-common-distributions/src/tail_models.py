"""Weibull lifetimes, normal QQ plots, heavy tails and rare-event rates (chapter 3.5 extension)."""
from __future__ import annotations

import math

import numpy as np
from scipy import stats


def weibull_pdf(t: np.ndarray | float, beta: float, eta: float) -> np.ndarray:
    """Weibull density (beta/eta) (t/eta)^(beta-1) exp(-(t/eta)^beta) for t >= 0."""
    t = np.asarray(t, dtype=float)
    z = np.maximum(t, 0.0) / eta
    return np.where(t >= 0, (beta / eta) * z ** (beta - 1) * np.exp(-(z ** beta)), 0.0)


def weibull_cdf(t: np.ndarray | float, beta: float, eta: float) -> np.ndarray:
    """P(T <= t) = 1 - exp(-(t/eta)^beta)."""
    z = np.maximum(np.asarray(t, dtype=float), 0.0) / eta
    return 1.0 - np.exp(-(z ** beta))


def weibull_hazard(t: np.ndarray | float, beta: float, eta: float) -> np.ndarray:
    """Hazard rate h(t) = pdf / survival = (beta/eta) (t/eta)^(beta-1)."""
    t = np.asarray(t, dtype=float)
    return (beta / eta) * (t / eta) ** (beta - 1)


def weibull_mean(beta: float, eta: float) -> float:
    """E[T] = eta * Gamma(1 + 1/beta)."""
    return eta * math.gamma(1.0 + 1.0 / beta)


def weibull_sample(n: int, beta: float, eta: float, seed: int = 0) -> np.ndarray:
    """Inverse-CDF sampler: T = eta * (-ln U)^(1/beta) with U uniform on (0, 1)."""
    u = np.random.default_rng(seed).random(n)
    return eta * (-np.log1p(-u)) ** (1.0 / beta)


def plotting_positions(n: int, kind: str = "hazen") -> np.ndarray:
    """Probabilities attached to the sorted sample.

    "hazen": (i - 0.5)/n.  "filliben": the medians of uniform order statistics
    that scipy.stats.probplot uses.
    """
    i = np.arange(1, n + 1, dtype=float)
    if kind == "hazen":
        return (i - 0.5) / n
    if kind == "filliben":
        u = (i - 0.3175) / (n + 0.365)
        u[-1] = 0.5 ** (1.0 / n)
        u[0] = 1.0 - u[-1]
        return u
    raise ValueError(kind)


def qq_normal(x: np.ndarray, kind: str = "hazen") -> tuple[np.ndarray, np.ndarray]:
    """Return (theoretical normal quantiles, sorted z-scores of x) for a QQ plot."""
    x = np.sort(np.asarray(x, dtype=float))
    z = (x - x.mean()) / x.std(ddof=1)
    return stats.norm.ppf(plotting_positions(len(x), kind)), z


def qq_correlation(x: np.ndarray) -> float:
    """Correlation of the QQ points: close to 1 when the data look normal."""
    th, z = qq_normal(x)
    return float(np.corrcoef(th, z)[0, 1])


def tail_probability_ratio(k_sigma: float, df: float) -> float:
    """P(|T| > k sd) for Student t(df) divided by the same event under a normal."""
    sd = math.sqrt(df / (df - 2.0))
    p_t = 2.0 * stats.t.sf(k_sigma * sd, df)
    p_n = 2.0 * stats.norm.sf(k_sigma)
    return float(p_t / p_n)


def poisson_rate_upper(k: int, exposure: float, conf: float = 0.95) -> float:
    """One-sided upper confidence bound for a Poisson rate after k events in `exposure`.

    Exact (Garwood): the rate lam solving P(X <= k | lam * exposure) = 1 - conf,
    which equals chi2.ppf(conf, 2k + 2) / (2 * exposure).
    """
    return float(stats.chi2.ppf(conf, 2 * k + 2) / (2.0 * exposure))


def poisson_rate_interval(k: int, exposure: float, conf: float = 0.95) -> tuple[float, float]:
    """Two-sided exact Poisson interval for the rate (lower bound 0 when k = 0)."""
    a = 1.0 - conf
    lo = 0.0 if k == 0 else stats.chi2.ppf(a / 2.0, 2 * k) / (2.0 * exposure)
    hi = stats.chi2.ppf(1.0 - a / 2.0, 2 * k + 2) / (2.0 * exposure)
    return float(lo), float(hi)


def poisson_rates_not_rejected(k: int, exposure: float, grid: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """Candidate rates that a one-sided test cannot reject: P(X <= k | lam*T) >= alpha."""
    grid = np.asarray(grid, dtype=float)
    return grid[stats.poisson.cdf(k, grid * exposure) >= alpha]
