"""Exhaustive and bootstrap permutation tests for a difference in means (chapter 3.11 extension)."""
from __future__ import annotations

from itertools import combinations
from math import comb

import numpy as np


def n_relabelings(n_x: int, n_y: int) -> int:
    """Number of distinct ways to split n_x + n_y pooled values into groups of sizes n_x and n_y."""
    return comb(n_x + n_y, n_x)


def exact_permutation_null(x, y) -> np.ndarray:
    """Difference in means for every one of the C(n_x + n_y, n_x) relabelings."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    pooled = np.concatenate([x, y])
    n, k = pooled.size, x.size
    idx = np.array(list(combinations(range(n), k)))
    sum_x = pooled[idx].sum(axis=1)
    return sum_x / k - (pooled.sum() - sum_x) / (n - k)


def exact_permutation_test(x, y) -> tuple[float, float]:
    """Exact two-sided p-value: the share of all relabelings at least as extreme as the data."""
    observed = float(np.mean(x) - np.mean(y))
    null = exact_permutation_null(x, y)
    return observed, float(np.mean(np.abs(null) >= abs(observed) - 1e-12))


def bootstrap_permutation_test(x, y, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float]:
    """Two-sided p-value from resampling both groups, with replacement, from the pooled data.

    Unlike shuffling, this also lets the group sizes' sampling noise show: it assumes
    both groups come from one common population, not just that labels are exchangeable.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    pooled = np.concatenate([x, y])
    rng = np.random.default_rng(seed)
    bx = pooled[rng.integers(0, pooled.size, (n_boot, x.size))].mean(axis=1)
    by = pooled[rng.integers(0, pooled.size, (n_boot, y.size))].mean(axis=1)
    observed = float(x.mean() - y.mean())
    count = np.sum(np.abs(bx - by) >= abs(observed) - 1e-12)
    return observed, float((count + 1) / (n_boot + 1))
