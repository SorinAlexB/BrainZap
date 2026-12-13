"""Profiling clusters and clustering mixed data with Gower's distance (chapter 6.14)."""
from __future__ import annotations

import numpy as np


def profile_clusters(X_raw: np.ndarray, labels: np.ndarray, centers_scaled: np.ndarray | None = None,
                     scaler=None) -> dict:
    """Sizes and centres in ORIGINAL units.

    If k-means ran on scaled data, pass its centres and the fitted scaler; the centres are mapped back
    with scaler.inverse_transform. Without a scaler the centres are the per-cluster means of X_raw.
    """
    X_raw, labels = np.asarray(X_raw, float), np.asarray(labels)
    ks = np.unique(labels)
    sizes = np.array([(labels == k).sum() for k in ks])
    raw_means = np.array([X_raw[labels == k].mean(axis=0) for k in ks])
    centers = raw_means if centers_scaled is None else scaler.inverse_transform(centers_scaled)
    return {"labels": ks, "sizes": sizes, "share": sizes / len(labels), "centers": centers, "raw_means": raw_means}


def tiny_clusters(sizes, min_share: float = 0.02) -> np.ndarray:
    """Indices of clusters holding less than min_share of the rows: often a handful of outliers, not a segment."""
    sizes = np.asarray(sizes)
    return np.flatnonzero(sizes < min_share * sizes.sum())


def gower_matrix(num: np.ndarray | None, cat: np.ndarray | None, weights=None) -> np.ndarray:
    """Gower dissimilarity: mean over features of |xi - xj| / range (numeric) or [xi != xj] (categorical)."""
    parts = []
    if num is not None and np.size(num):
        num = np.asarray(num, float)
        rng = np.ptp(num, axis=0)
        rng[rng == 0] = 1.0
        parts += [np.abs(num[:, None, j] - num[None, :, j]) / rng[j] for j in range(num.shape[1])]
    if cat is not None and np.size(cat):
        cat = np.asarray(cat)
        parts += [(cat[:, None, j] != cat[None, :, j]).astype(float) for j in range(cat.shape[1])]
    stack = np.stack(parts)
    w = np.ones(len(parts)) if weights is None else np.asarray(weights, float)
    return np.tensordot(w / w.sum(), stack, axes=1)


def make_mixed_groups(n: int = 300, seed: int = 0, sep: float = 3.0, p_cat: float = 0.8, n_copies: int = 3):
    """Three planted groups in mixed data, plus a nuisance fact recorded in several binary columns.

    Group signal: two numeric columns (centres `sep` apart) and one 3-level category that matches the group
    with probability p_cat. Nuisance: a balanced hidden bit L stored in `n_copies` binary columns, each a
    noisy copy (95% agreement) of L, like several flags that all record the same underlying fact.

    Returns (numeric (n, 2), codes (n, 1 + n_copies) = [category, copies...], group labels, hidden bit L).
    """
    rng = np.random.default_rng(seed)
    g = rng.integers(0, 3, n)
    centers = np.array([[0.0, 0.0], [1.0, 0.3], [0.4, 1.0]]) * sep
    num = centers[g] + rng.normal(0, 1.0, (n, 2))
    cat = np.where(rng.uniform(size=n) < p_cat, g, rng.integers(0, 3, n))
    L = rng.integers(0, 2, n)
    copies = np.column_stack([np.where(rng.uniform(size=n) < 0.95, L, 1 - L) for _ in range(n_copies)])
    return num, np.column_stack([cat, copies]), g, L
