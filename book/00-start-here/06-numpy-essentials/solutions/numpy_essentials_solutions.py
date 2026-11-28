"""Reference solutions for the chapter 0.6 exercises.

Exercise 1 (shapes).
(a) (4, 3): (3,) is treated as (1, 3).
(b) error: rightmost sizes 3 and 4 differ and neither is 1.
(c) (4, 5): an outer product.
(d) (2, 4): axis 1 disappears.
(e) (5, 7): inner sizes 2 and 2 match.
(f) (3, 2): reshape gives (2, 3), .T swaps it.
"""
from __future__ import annotations

import numpy as np

from numpy_essentials import pairwise_sq_dists


def normalize_rows(X: np.ndarray) -> np.ndarray:
    """Each row divided by its Euclidean norm; zero rows stay zero."""
    X = np.asarray(X, dtype=float)
    norms = np.sqrt((X ** 2).sum(axis=1, keepdims=True))   # shape (n, 1)
    safe = np.where(norms == 0, 1.0, norms)                 # avoid 0 / 0
    return X / safe


def broadcast_shape(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    """The broadcast shape of two shapes, by NumPy's rule."""
    n = max(len(a), len(b))
    a = (1,) * (n - len(a)) + tuple(a)    # missing dimensions count as 1
    b = (1,) * (n - len(b)) + tuple(b)
    out = []
    for x, y in zip(a, b):
        if x == y or y == 1:
            out.append(x)
        elif x == 1:
            out.append(y)
        else:
            raise ValueError(f"shapes {a} and {b} are not compatible")
    return tuple(out)


def moving_average(x: np.ndarray, w: int) -> np.ndarray:
    """Means of all windows of w consecutive values, via cumulative sums.

    For very long or large-valued series the difference of two big cumulative
    sums loses digits (see 1.7); np.convolve or a sliding-window view avoids it.
    """
    x = np.asarray(x, dtype=float)
    if not 1 <= w <= len(x):
        raise ValueError("need 1 <= w <= len(x)")
    c = np.concatenate([[0.0], np.cumsum(x)])   # c[i] = x[0] + ... + x[i-1]
    return (c[w:] - c[:-w]) / w                 # sum of x[i:i+w] = c[i+w] - c[i]


def bootstrap_means(x: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """Means of n_boot resamples (with replacement) of x."""
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    return x[idx].mean(axis=1)


def kmeans_step(X: np.ndarray, C: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Assign points to the nearest centre, then move centres to their points' mean."""
    X, C = np.asarray(X, dtype=float), np.asarray(C, dtype=float)
    labels = pairwise_sq_dists(X, C).argmin(axis=1)
    sums = np.zeros_like(C)
    np.add.at(sums, labels, X)                        # sums[labels[i]] += X[i]
    counts = np.bincount(labels, minlength=len(C))
    new = C.copy()
    filled = counts > 0
    new[filled] = sums[filled] / counts[filled, None]
    return labels, new
