"""Hypothesis tests, multiple-testing corrections and power from chapter 3.11.

Test statistics are computed from their formulas; SciPy is used only for the
tail probabilities of the t, chi-square and normal distributions.
"""
from __future__ import annotations

from statistics import NormalDist

import numpy as np
from scipy import stats


def _two_sided_t_pvalue(t: float, df: float) -> float:
    return float(2 * stats.t.sf(abs(t), df))


def one_sample_t_test(x, mu0: float = 0.0) -> tuple[float, float]:
    """Test H0: mean = mu0. Returns (t statistic, two-sided p-value)."""
    x = np.asarray(x, dtype=float)
    n = x.size
    t = (x.mean() - mu0) / (x.std(ddof=1) / np.sqrt(n))
    return float(t), _two_sided_t_pvalue(t, n - 1)


def welch_t_test(x, y) -> tuple[float, float]:
    """Test H0: mean(x) = mean(y) without assuming equal variances. Returns (t, p)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    vx, vy = x.var(ddof=1) / x.size, y.var(ddof=1) / y.size
    t = (x.mean() - y.mean()) / np.sqrt(vx + vy)
    df = (vx + vy) ** 2 / (vx ** 2 / (x.size - 1) + vy ** 2 / (y.size - 1))
    return float(t), _two_sided_t_pvalue(t, df)


def paired_t_test(before, after) -> tuple[float, float]:
    """Paired test: a one-sample t test on the differences after - before."""
    return one_sample_t_test(np.asarray(after, dtype=float) - np.asarray(before, dtype=float), 0.0)


def chi2_independence(table) -> tuple[float, int, float, np.ndarray]:
    """Pearson chi-square test of independence for a contingency table of counts.

    Returns (statistic, degrees of freedom, p-value, expected counts). No continuity correction.
    """
    obs = np.asarray(table, dtype=float)
    expected = np.outer(obs.sum(axis=1), obs.sum(axis=0)) / obs.sum()
    stat = ((obs - expected) ** 2 / expected).sum()
    df = (obs.shape[0] - 1) * (obs.shape[1] - 1)
    return float(stat), int(df), float(stats.chi2.sf(stat, df)), expected


def permutation_test(x, y, n_perm: int = 10_000, seed: int = 0) -> tuple[float, float]:
    """Two-sided permutation test for a difference in means.

    Shuffles the group labels n_perm times. The p-value counts the observed
    arrangement as one of the permutations, so it is never exactly 0.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    pooled = np.concatenate([x, y])
    observed = x.mean() - y.mean()
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_perm):
        perm = rng.permutation(pooled)
        diff = perm[:x.size].mean() - perm[x.size:].mean()
        count += abs(diff) >= abs(observed) - 1e-12
    return float(observed), (count + 1) / (n_perm + 1)


def bonferroni(pvalues, alpha: float = 0.05) -> np.ndarray:
    """Reject H0_i when p_i <= alpha / m. Controls the family-wise error rate."""
    p = np.asarray(pvalues, dtype=float)
    return p <= alpha / p.size


def benjamini_hochberg(pvalues, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Benjamini-Hochberg step-up procedure. Controls the false discovery rate.

    Sort p-values; find the largest k with p_(k) <= k * alpha / m; reject the k
    smallest. Returns (reject mask, BH-adjusted p-values) in the original order.
    """
    p = np.asarray(pvalues, dtype=float)
    m = p.size
    order = np.argsort(p)
    ranked = p[order]
    below = ranked <= np.arange(1, m + 1) * alpha / m
    reject = np.zeros(m, dtype=bool)
    if below.any():
        k = np.nonzero(below)[0].max()
        reject[order[:k + 1]] = True
    # adjusted p_(i) = min over j >= i of m * p_(j) / j, capped at 1
    adj_sorted = np.minimum.accumulate((ranked * m / np.arange(1, m + 1))[::-1])[::-1]
    adjusted = np.empty(m)
    adjusted[order] = np.minimum(adj_sorted, 1.0)
    return reject, adjusted


def power_two_sample(effect_size: float, n_per_group: int, alpha: float = 0.05) -> float:
    """Approximate power of a two-sided two-sample z test.

    effect_size is Cohen's d = (mu1 - mu2) / sigma. The tiny chance of rejecting
    in the wrong tail is included.
    """
    z = NormalDist().inv_cdf(1 - alpha / 2)
    shift = abs(effect_size) / np.sqrt(2 / n_per_group)
    nd = NormalDist()
    return float(nd.cdf(shift - z) + nd.cdf(-shift - z))


def sample_size_two_sample(effect_size: float, power: float = 0.8, alpha: float = 0.05) -> int:
    """Per-group n for a two-sided two-sample z test: 2 (z_(1-alpha/2) + z_power)^2 / d^2, rounded up."""
    nd = NormalDist()
    n = 2 * (nd.inv_cdf(1 - alpha / 2) + nd.inv_cdf(power)) ** 2 / effect_size ** 2
    return int(np.ceil(n))


def simulated_power(effect_size: float, n_per_group: int, alpha: float = 0.05,
                    n_sim: int = 5_000, seed: int = 0) -> float:
    """Fraction of simulated experiments (normal data, sd 1) where Welch's test rejects."""
    rng = np.random.default_rng(seed)
    a = rng.normal(effect_size, 1.0, size=(n_sim, n_per_group))
    b = rng.normal(0.0, 1.0, size=(n_sim, n_per_group))
    va, vb = a.var(axis=1, ddof=1) / n_per_group, b.var(axis=1, ddof=1) / n_per_group
    t = (a.mean(axis=1) - b.mean(axis=1)) / np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (n_per_group - 1) + vb ** 2 / (n_per_group - 1))
    p = 2 * stats.t.sf(np.abs(t), df)
    return float((p < alpha).mean())
