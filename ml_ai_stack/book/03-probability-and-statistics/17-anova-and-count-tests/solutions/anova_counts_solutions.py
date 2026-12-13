"""Reference solutions for the chapter 3.17 exercises.

Exercise 1 (decomposition, written). With groups j and group means y_j:
y_ij - y = (y_j - y) + (y_ij - y_j). Squaring and summing, the cross term
2 * sum_j (y_j - y) * sum_i (y_ij - y_j) is zero because the deviations within each group
sum to zero (this is the step that uses the fact). So SS_total = SS_between + SS_within.

Exercise 2 (`family_wise_error`). For k = 2, 4, 8 the value is 0.05, 0.265, 0.762. It is a little
too high in reality because the pairwise tests share groups and are not independent.

Exercise 3 (`tukey_pairs`). Pairwise Tukey HSD p-values from the studentized range distribution.

Exercise 4 (`fisher_from_counts`). The table [[6, 14], [12, 8]] has every cell at least 5, yet
the chi-square p-value is 0.057 and Fisher's exact p-value is 0.111: the
two p-values still differ by a factor of about two.

Exercise 5 (`anova_power`). With equal means the rejection rate is near 0.05. For means
(0, 0.5, 1.0) and sd 1, about 21 observations per group give 80% power (0.81 at n = 21).

Exercise 6 (`last_digit_pvalue`). A list rounded to multiples of 5 has only the last digits 0 and 5, so the screen
rejects it at once; but honest data that people round on purpose (prices, estimates) fails the same way, so the last digit flags
rounding rather than fabrication. Interior digits are rarely rounded on purpose.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy import stats


def tukey_pairs(groups) -> dict:
    """Pairwise Tukey HSD p-values {(i, j): p}, using the studentized range distribution."""
    groups = [np.asarray(g, float) for g in groups]
    k = len(groups)
    n = np.array([len(g) for g in groups])
    df = n.sum() - k
    mse = sum(((g - g.mean()) ** 2).sum() for g in groups) / df
    out = {}
    for i, j in combinations(range(k), 2):
        se = np.sqrt(mse / 2 * (1 / n[i] + 1 / n[j]))
        q = abs(groups[i].mean() - groups[j].mean()) / se
        out[(i, j)] = float(stats.studentized_range.sf(q, k, df))
    return out


def fisher_from_counts(a: int, b: int, c: int, d: int) -> float:
    """Two-sided Fisher exact p-value of the table [[a, b], [c, d]]."""
    from anova_counts import fisher_exact_2x2
    return fisher_exact_2x2([[a, b], [c, d]])


def last_digit_pvalue(values) -> float:
    """Chi-square uniformity p-value for the last digits of integers."""
    last = np.abs(np.asarray(values, dtype=int)) % 10
    return float(stats.chisquare(np.bincount(last, minlength=10)).pvalue)


def anova_power(means, sd: float, n_per_group: int, alpha: float = 0.05, reps: int = 500, seed: int = 0) -> float:
    """Simulated power of the one-way ANOVA F-test for the given true group means."""
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(reps):
        groups = [rng.normal(m, sd, n_per_group) for m in means]
        hits += stats.f_oneway(*groups).pvalue < alpha
    return hits / reps


def family_wise_error(k_groups: int, alpha: float = 0.05) -> float:
    """Chance of at least one false positive over all C(k, 2) independent pairwise tests."""
    m = k_groups * (k_groups - 1) // 2
    return 1 - (1 - alpha) ** m
