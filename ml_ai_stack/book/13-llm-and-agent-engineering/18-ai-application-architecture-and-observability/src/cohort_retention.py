"""Monthly actives versus cohort retention (chapter 13.18, Step 4b).

A synthetic product acquires more new users every month while each new cohort stays less well than the
one before. The number of monthly active users (MAU) can stay flat through this, because new arrivals
replace the people who leave; the cohort retention triangle shows the decline.
"""
from __future__ import annotations

import numpy as np


def simulate_activity(n_months: int = 12, seed: int = 0) -> tuple[list[int], list[set[int]]]:
    """Return (cohort of each user, set of active months of each user).

    Cohort c has 3000 + 600 c users. A user is active in the month they join, and each following month
    they stay active with probability `stay`, and once they leave they never return. The monthly
    stay probability of cohort c falls from 0.85 for the first cohort by 0.04 per cohort.
    """
    rng = np.random.default_rng(seed)
    cohort_of, active = [], []
    for c in range(n_months):
        n = 3000 + 600 * c
        stay = max(0.2, 0.85 - 0.04 * c)
        alive = np.ones(n, dtype=bool)
        months = [set() for _ in range(n)]
        for t in range(c, n_months):
            if t > c:
                alive &= rng.random(n) < stay
            for i in np.flatnonzero(alive):
                months[i].add(t)
        cohort_of.extend([c] * n)
        active.extend(months)
    return cohort_of, active


def mau(active: list[set[int]], n_months: int) -> list[int]:
    """Users active in each month."""
    out = [0] * n_months
    for months in active:
        for t in months:
            out[t] += 1
    return out


def cohort_triangle(cohort_of: list[int], active: list[set[int]], n_months: int) -> np.ndarray:
    """counts[c, k] = users of cohort c active k months after joining (NaN where the month has not happened)."""
    counts = np.full((n_months, n_months), np.nan)
    for c in range(n_months):
        counts[c, : n_months - c] = 0
    for c, months in zip(cohort_of, active):
        for t in months:
            counts[c, t - c] += 1
    return counts


def retention_triangle(counts: np.ndarray) -> np.ndarray:
    """Counts divided by the cohort's size (its age-0 count): the share still active k months later."""
    return counts / counts[:, [0]]


def diagonal_sums(counts: np.ndarray) -> list[float]:
    """Sum of counts[c, t - c] over cohorts c <= t for each calendar month t: equals MAU."""
    n = counts.shape[0]
    return [float(sum(counts[c, t - c] for c in range(t + 1))) for t in range(n)]
