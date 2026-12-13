"""Reference solutions for the chapter 3.8 exercises.

Exercise 1. SE = 38,700 / sqrt(100) = 3,870. SE <= 1,000 needs n >= (38,700 / 1,000)^2 = 1,497.7,
so n = 1,498. The standard deviation is a property of the population and does not shrink.

Exercise 2 (proof). Let I_j = 1 if original point j appears at least once. Each of the n draws
misses point j with probability 1 - 1/n, independently, so P(I_j = 1) = 1 - (1 - 1/n)^n and
E[number distinct] = n (1 - (1 - 1/n)^n). The fraction tends to 1 - 1/e = 0.6321.

Exercise 6 (why). The ordinary bootstrap treats observations as independent and so destroys the
positive autocorrelation that inflates the variance of the mean. Blocks keep most of the
dependence inside each block, at the cost of some bias at block boundaries.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats

from bootstrap_scratch import bootstrap_distribution, coverage, sampling_distribution


def se_of_mean(sd: float, n: int) -> float:
    """Exercise 1: sd / sqrt(n)."""
    return sd / math.sqrt(n)


def n_for_se(sd: float, target: float) -> int:
    """Exercise 1: smallest n with sd / sqrt(n) <= target."""
    return math.ceil((sd / target) ** 2 - 1e-9)


def distinct_fraction(n: int) -> float:
    """Exercise 2: expected fraction of distinct original points in a bootstrap sample."""
    return 1 - (1 - 1 / n) ** n


def paired_models(n: int = 400, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Exercise 3: correctness indicators (0/1) of two models on the same n examples.

    A shared per-example difficulty makes their errors positively correlated.
    """
    rng = np.random.default_rng(seed)
    difficulty = rng.random(n)
    # Each model's score mixes the shared difficulty with a little model-specific noise;
    # a model is right on the examples where its score is below its accuracy quantile.
    u = 0.85 * difficulty + 0.15 * rng.random(n)
    v = 0.85 * difficulty + 0.15 * rng.random(n)
    a = (u < np.quantile(u, 0.82)).astype(float)
    b = (v < np.quantile(v, 0.78)).astype(float)
    return a, b


def paired_difference_ci(a: np.ndarray, b: np.ndarray, n_resamples: int = 9999,
                         seed: int = 0) -> tuple[float, float, float]:
    """Exercise 3: (accuracy difference, percentile CI low, high), resampling examples."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, (n_resamples, a.size))
    diffs = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return float(a.mean() - b.mean()), float(lo), float(hi)


def coverage_n200(experiments: int = 1000, seed: int = 11) -> dict[str, float]:
    """Exercise 4: coverage of the four methods for exponential data, n = 200."""
    expo = lambda r, n: r.exponential(1.0, n)
    return {m: coverage(expo, 1.0, np.mean, n=200, method=m, experiments=experiments,
                        n_resamples=1000, seed=seed)
            for m in ("normal", "percentile", "basic", "bca")}


def median_se_formula(n: int, mu: float = 10.8, sigma: float = 0.6) -> float:
    """Exercise 5: 1 / (2 f(m) sqrt(n)) for the log-normal, median m = exp(mu)."""
    dist = stats.lognorm(s=sigma, scale=math.exp(mu))
    m = dist.median()
    return 1 / (2 * dist.pdf(m) * math.sqrt(n))


def median_se_simulated(n: int, reps: int = 4000, mu: float = 10.8, sigma: float = 0.6,
                        seed: int = 0) -> float:
    """Exercise 5: standard deviation of sample medians over fresh log-normal samples."""
    rng = np.random.default_rng(seed)
    return float(np.median(rng.lognormal(mu, sigma, (reps, n)), axis=1).std(ddof=1))


def ar1(n: int, phi: float, seed: int = 0) -> np.ndarray:
    """Exercise 6: AR(1) series started from its stationary distribution."""
    rng = np.random.default_rng(seed)
    x = np.empty(n)
    x[0] = rng.normal() / math.sqrt(1 - phi ** 2)
    eps = rng.normal(size=n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + eps[t]
    return x


def moving_block_bootstrap_means(x: np.ndarray, block: int, n_resamples: int = 2000,
                                 seed: int = 0) -> np.ndarray:
    """Exercise 6: means of series rebuilt from random overlapping blocks of length `block`."""
    rng = np.random.default_rng(seed)
    n = x.size
    k = math.ceil(n / block)
    starts = rng.integers(0, n - block + 1, (n_resamples, k))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_resamples, -1)[:, :n]
    return x[idx].mean(axis=1)


def ar1_se_comparison(n: int = 500, phi: float = 0.7, block: int = 25, seed: int = 0) -> dict[str, float]:
    """Exercise 6: approximate true SE, ordinary bootstrap SE, block bootstrap SE."""
    x = ar1(n, phi, seed)
    approx_true = math.sqrt(1 / (1 - phi) ** 2 / n)
    iid = bootstrap_distribution(x, np.mean, 2000, seed=seed + 1).std(ddof=1)
    blocks = moving_block_bootstrap_means(x, block, 2000, seed=seed + 2).std(ddof=1)
    return {"true": approx_true, "iid": float(iid), "block": float(blocks)}
