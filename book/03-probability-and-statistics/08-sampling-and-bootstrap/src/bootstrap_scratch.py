"""Chapter 3.8: sampling distributions, standard errors and the bootstrap from scratch.

Statistics are passed as functions `stat(x, axis)` that reduce along `axis`
(np.mean, np.median, ...), so a whole batch of resamples is evaluated at once.
The resampling matches scipy.stats.bootstrap's: one call
rng.integers(0, n, (n_resamples, n)), so with the same seed the bootstrap
distributions are identical.
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
from scipy.special import ndtr, ndtri

Statistic = Callable[..., np.ndarray]


def sampling_distribution(population: np.ndarray, stat: Statistic, n: int, reps: int,
                          replace: bool = False, seed: int = 0) -> np.ndarray:
    """reps values of stat on fresh samples of size n drawn from the population."""
    rng = np.random.default_rng(seed)
    population = np.asarray(population)
    if replace:
        idx = rng.integers(0, population.size, (reps, n))
    else:
        idx = np.array([rng.choice(population.size, n, replace=False) for _ in range(reps)])
    return stat(population[idx], axis=1)


def finite_population_correction(N: int, n: int) -> float:
    """Factor sqrt((N - n)/(N - 1)) that shrinks the SE when sampling without replacement."""
    return math.sqrt((N - n) / (N - 1))


def bootstrap_distribution(data: np.ndarray, stat: Statistic, n_resamples: int = 9999,
                           seed: int = 0) -> np.ndarray:
    """stat on n_resamples resamples of the data, each of size n drawn with replacement."""
    data = np.asarray(data)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, data.size, (n_resamples, data.size))
    return stat(data[idx], axis=-1)


def bootstrap_se(boot: np.ndarray) -> float:
    """Bootstrap standard error: the standard deviation of the bootstrap distribution."""
    return float(np.std(boot, ddof=1))


def ci_percentile(boot: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Percentile interval: the alpha/2 and 1 - alpha/2 quantiles of the bootstrap distribution."""
    a = (1 - level) / 2
    lo, hi = np.quantile(boot, [a, 1 - a])
    return float(lo), float(hi)


def ci_basic(boot: np.ndarray, theta_hat: float, level: float = 0.95) -> tuple[float, float]:
    """Basic (reverse percentile) interval: (2 theta_hat - q_hi, 2 theta_hat - q_lo)."""
    lo, hi = ci_percentile(boot, level)
    return 2 * theta_hat - hi, 2 * theta_hat - lo


def ci_normal(boot: np.ndarray, theta_hat: float, level: float = 0.95) -> tuple[float, float]:
    """Normal interval theta_hat +/- z * bootstrap SE."""
    z = float(ndtri(1 - (1 - level) / 2))
    se = bootstrap_se(boot)
    return theta_hat - z * se, theta_hat + z * se


def jackknife(data: np.ndarray, stat: Statistic) -> np.ndarray:
    """stat on each of the n leave-one-out samples."""
    data = np.asarray(data)
    n = data.size
    keep = ~np.eye(n, dtype=bool)                   # row i drops observation i
    loo = np.broadcast_to(data, (n, n))[keep].reshape(n, n - 1)
    return stat(loo, axis=-1)


def bca_quantile_levels(data: np.ndarray, stat: Statistic, boot: np.ndarray,
                        level: float = 0.95) -> tuple[float, float, float, float]:
    """BCa adjusted quantile levels (alpha1, alpha2), with z0 and the acceleration a.

    z0 = Phi^{-1}(share of bootstrap values below theta_hat, ties counted half)
    a  = sum d^3 / (6 (sum d^2)^{3/2}),  d_i = mean(jackknife) - jackknife_i
    alpha_k = Phi(z0 + (z0 + z_k) / (1 - a (z0 + z_k))),  z_k = Phi^{-1}(alpha/2), Phi^{-1}(1 - alpha/2)
    """
    theta_hat = float(stat(np.asarray(data), axis=-1))
    share = (np.count_nonzero(boot < theta_hat) + np.count_nonzero(boot <= theta_hat)) / (2 * boot.size)
    z0 = float(ndtri(share))
    jk = jackknife(data, stat)
    d = jk.mean() - jk
    a = float((d ** 3).sum() / (6 * (d ** 2).sum() ** 1.5))
    alpha = (1 - level) / 2
    out = []
    for z in (float(ndtri(alpha)), float(ndtri(1 - alpha))):
        out.append(float(ndtr(z0 + (z0 + z) / (1 - a * (z0 + z)))))
    return out[0], out[1], z0, a


def ci_bca(data: np.ndarray, stat: Statistic, boot: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Bias-corrected and accelerated (BCa) bootstrap interval (Efron 1987)."""
    a1, a2, _, _ = bca_quantile_levels(data, stat, boot, level)
    lo, hi = np.quantile(boot, [a1, a2])
    return float(lo), float(hi)


def coverage(sampler: Callable[[np.random.Generator, int], np.ndarray], true_value: float,
             stat: Statistic, n: int, method: str, experiments: int = 1000,
             n_resamples: int = 2000, level: float = 0.95, seed: int = 0) -> float:
    """Fraction of simulated experiments whose bootstrap interval contains true_value."""
    rng = np.random.default_rng(seed)
    hits = 0
    for e in range(experiments):
        x = sampler(rng, n)
        boot = bootstrap_distribution(x, stat, n_resamples, seed=seed * 100_003 + e)
        th = float(stat(x, axis=-1))
        if method == "percentile":
            lo, hi = ci_percentile(boot, level)
        elif method == "basic":
            lo, hi = ci_basic(boot, th, level)
        elif method == "normal":
            lo, hi = ci_normal(boot, th, level)
        elif method == "bca":
            lo, hi = ci_bca(x, stat, boot, level)
        else:
            raise ValueError(f"unknown method {method!r}")
        hits += lo <= true_value <= hi
    return hits / experiments
