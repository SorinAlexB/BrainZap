"""Reference solutions for the chapter 3.11 exercises.

Exercise 1. P(at least one false positive) = 1 - (1 - alpha)^m for m independent
true nulls. At alpha = 0.05 it first exceeds 0.5 at m = 14 (1 - 0.95^14 = 0.512;
m = 13 gives 0.487).

Exercise 2 (ASA statement). (a) False: p is computed assuming H0, so it cannot be
the probability of H0. (b) False: a small p can come from a huge sample and a
trivial effect; p is not an effect size. (c) True: that is what "incompatibility
with the model" means. (d) False: p = 0.2 may come from an underpowered study;
absence of evidence is not evidence of absence.

Exercise 3. Expected count 20 per face; chi2 = 270/20 = 13.5 with 5 df,
p = 0.019. At alpha = 0.05 reject "the die is fair" (mostly driven by the 9 and the 30).

Exercise 6. Among significant results the estimated effect is biased upward
when power is low: only the samples that overshot the true effect cross the
threshold. With d = 0.3 and n = 20 per group (power about 0.15) the average
significant estimate is more than twice the true effect. With n = 400 (power
near 1) almost every result is significant and the bias disappears.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from hypothesis_tests import welch_t_test


def fwer_independent(m: int, alpha: float = 0.05) -> float:
    """Chance of at least one false positive among m independent true nulls."""
    return 1 - (1 - alpha) ** m


def chi2_goodness_of_fit(observed, probs) -> tuple[float, float]:
    """Pearson chi-square test that counts follow the given category probabilities.
    Returns (statistic, p-value) with k - 1 degrees of freedom."""
    obs = np.asarray(observed, dtype=float)
    expected = obs.sum() * np.asarray(probs, dtype=float)
    stat = ((obs - expected) ** 2 / expected).sum()
    return float(stat), float(stats.chi2.sf(stat, obs.size - 1))


def permutation_test_stat(x, y, statistic, n_perm: int = 10_000, seed: int = 0) -> tuple[float, float]:
    """Two-sided permutation test for any statistic(a, b) of two samples."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    pooled = np.concatenate([x, y])
    observed = statistic(x, y)
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_perm):
        perm = rng.permutation(pooled)
        count += abs(statistic(perm[:x.size], perm[x.size:])) >= abs(observed) - 1e-12
    return float(observed), (count + 1) / (n_perm + 1)


def holm(pvalues, alpha: float = 0.05) -> np.ndarray:
    """Holm step-down: compare the i-th smallest p (i from 1) to alpha / (m - i + 1),
    stop at the first failure. Controls FWER and rejects at least as much as Bonferroni."""
    p = np.asarray(pvalues, dtype=float)
    m = p.size
    order = np.argsort(p)
    reject = np.zeros(m, dtype=bool)
    for i, idx in enumerate(order):
        if p[idx] <= alpha / (m - i):
            reject[idx] = True
        else:
            break
    return reject


def significant_effect_inflation(d: float, n: int, n_sim: int = 4_000, alpha: float = 0.05,
                                 seed: int = 0) -> tuple[float, float]:
    """Simulate two-group experiments with true effect d (sd 1). Return
    (power, mean estimated effect among the significant experiments)."""
    rng = np.random.default_rng(seed)
    est = []
    for _ in range(n_sim):
        a, b = rng.normal(d, 1, n), rng.normal(0, 1, n)
        _, p = welch_t_test(a, b)
        if p <= alpha and a.mean() > b.mean():
            est.append(a.mean() - b.mean())
    return len(est) / n_sim, float(np.mean(est))
