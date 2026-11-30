"""Holm, Scheffe and a resampling estimate of the FDR (chapter 3.11, Steps 6 and 9)."""
from __future__ import annotations

import numpy as np
from scipy import stats


def holm(pvalues, alpha: float = 0.05) -> np.ndarray:
    """Holm's step-down procedure; returns the reject mask in the original order.

    Sort the p-values, reject p_(j) while p_(j) <= alpha / (m - j + 1) (j = 1, ..., m) and stop at
    the first failure. Controls the family-wise error rate under any dependence and rejects at
    least everything Bonferroni rejects.
    """
    p = np.asarray(pvalues, dtype=float)
    m = p.size
    order = np.argsort(p)
    passes = p[order] <= alpha / (m - np.arange(m))
    k = int(np.argmin(passes)) if not passes.all() else m     # first failure ends the rejections
    reject = np.zeros(m, dtype=bool)
    reject[order[:k]] = True
    return reject


def scheffe_critical(k: int, n: int, alpha: float = 0.05) -> float:
    """Critical |t| for any contrast among k group means (n observations in total): sqrt((k-1) F_{k-1,n-k,alpha})."""
    return float(np.sqrt((k - 1) * stats.f.ppf(1 - alpha, k - 1, n - k)))


def tukey_critical(k: int, n: int, alpha: float = 0.05) -> float:
    """Critical |t| for pairwise differences of k group means: the studentized-range quantile over sqrt(2)."""
    return float(stats.studentized_range.ppf(1 - alpha, k, n - k) / np.sqrt(2))


def scheffe_contrast_test(groups, weights) -> tuple[float, float]:
    """Test the contrast sum_k w_k * mean_k = 0 with Scheffe's adjustment.

    Returns (t, p) where p = P(F_{k-1, n-k} >= t^2 / (k-1)); it stays valid however the weights were chosen.
    The weights must sum to zero.
    """
    gs = [np.asarray(g, dtype=float) for g in groups]
    w = np.asarray(weights, dtype=float)
    if abs(w.sum()) > 1e-12:
        raise ValueError("contrast weights must sum to zero")
    k, n = len(gs), sum(len(g) for g in gs)
    ns = np.array([len(g) for g in gs])
    mse = sum(((g - g.mean()) ** 2).sum() for g in gs) / (n - k)
    est = sum(wi * g.mean() for wi, g in zip(w, gs))
    t = est / np.sqrt(mse * (w ** 2 / ns).sum())
    return float(t), float(stats.f.sf(t ** 2 / (k - 1), k - 1, n - k))


def two_sample_t_stats(X, labels) -> np.ndarray:
    """Pooled-variance two-sample t statistic for every column of X; labels is a boolean vector (group 1)."""
    X = np.asarray(X, dtype=float)
    a, b = X[labels], X[~labels]
    na, nb = len(a), len(b)
    sp2 = (((a - a.mean(0)) ** 2).sum(0) + ((b - b.mean(0)) ** 2).sum(0)) / (na + nb - 2)
    return (a.mean(0) - b.mean(0)) / np.sqrt(sp2 * (1 / na + 1 / nb))


def permutation_null_stats(X, labels, n_perm: int = 200, seed: int = 0) -> np.ndarray:
    """Null t statistics: shuffle the group labels n_perm times; returns an (n_perm, m) array."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels, dtype=bool)
    return np.array([two_sample_t_stats(X, rng.permutation(labels)) for _ in range(n_perm)])


def resampling_fdr(T, T_null, q: float = 0.05) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Resampling FDR estimate. FDRhat(c) = [#{|T*| >= c} / B] / #{|T| >= c}.

    T: the m observed statistics; T_null: the (B, m) permutation statistics, pooled over all m*B entries.
    Returns (c, rejected mask, grid of thresholds, FDRhat on the grid), where c is the smallest observed |T|
    with FDRhat <= q (inf and no rejections if none qualifies).
    """
    T, T_null = np.asarray(T, dtype=float), np.asarray(T_null, dtype=float)
    B = T_null.shape[0]
    pooled = np.sort(np.abs(T_null).ravel())
    grid = np.sort(np.abs(T))
    v_hat = (pooled.size - np.searchsorted(pooled, grid, side="left")) / B     # expected false rejections
    r = np.abs(T).size - np.arange(grid.size)                                   # #{|T| >= c} for sorted grid
    fdr = v_hat / r
    ok = np.nonzero(fdr <= q)[0]
    if ok.size == 0:
        return float("inf"), np.zeros(T.size, dtype=bool), grid, fdr
    c = grid[ok[0]]
    return float(c), np.abs(T) >= c, grid, fdr
