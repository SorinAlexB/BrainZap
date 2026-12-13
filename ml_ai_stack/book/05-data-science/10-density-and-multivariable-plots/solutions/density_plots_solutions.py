"""Reference solutions for the chapter 5.10 exercises.

Exercise 1 (written). The Gaussian kernel is the density of N(0, 1), so each term K((x - x_i)/h)/h is the
density of N(x_i, h^2); f-hat is the equally weighted mixture of n such bumps, which integrates to 1.

Exercise 2 (`mass_below_zero`, in src/density_plots.py). The share of a Gaussian KDE's probability mass below zero: mean of Phi(-x_i/h).

Exercise 3 (`ise_against_normal`, in src/density_plots.py). Average integrated squared error of the KDE against the true N(0, 1) density.

Exercise 4 (`loo_cv_bandwidth`). Pick h that maximises the leave-one-out log-likelihood
sum_i log f_{-i}(x_i), where f_{-i} is the KDE without point i. A tiny h scores badly because each left-out point
is far from all others' bumps; a huge h scores badly because the curve is flat.

Exercise 5 (`critical_bandwidth`). Silverman's critical bandwidth: the smallest h at which the KDE has one mode.
Bisect on h, since the number of modes of a Gaussian KDE never increases as h grows.

Also here: `ordered_violin_widths` extracts the half-widths of a matplotlib violin polygon (used by the tests).
"""
from __future__ import annotations

import numpy as np

from density_plots import kde, n_modes


def loo_cv_bandwidth(data, candidates) -> float:
    """The candidate bandwidth with the largest leave-one-out log-likelihood (Gaussian kernel)."""
    x = np.asarray(data, float)
    n = len(x)
    best, best_ll = None, -np.inf
    for h in candidates:
        u = (x[:, None] - x[None, :]) / h
        k = np.exp(-0.5 * u ** 2) / np.sqrt(2 * np.pi)
        np.fill_diagonal(k, 0.0)
        f = k.sum(axis=1) / ((n - 1) * h)
        ll = float(np.log(np.maximum(f, 1e-300)).sum())
        if ll > best_ll:
            best, best_ll = float(h), ll
    return best


def critical_bandwidth(data, lo: float = 0.01, hi: float = 20.0, tol: float = 1e-3) -> float:
    """Smallest h for which the Gaussian KDE of `data` is unimodal."""
    x = np.asarray(data, float)
    grid = np.linspace(x.min() - 15, x.max() + 15, 6001)
    while hi - lo > tol:
        mid = (lo + hi) / 2
        if n_modes(kde(grid, x, mid), min_height=0.0) <= 1:
            hi = mid
        else:
            lo = mid
    return hi


def ordered_violin_widths(vertices: np.ndarray, position: float) -> tuple[np.ndarray, np.ndarray]:
    """From the vertices of a matplotlib violin body return (y values, right half-width) in increasing y."""
    v = np.asarray(vertices)
    right = v[(v[:, 0] >= position - 1e-12)]
    right = right[np.argsort(right[:, 1])]
    # the closed polygon repeats its first point and has a left and right side; keep unique ys of the right side
    ys, idx = np.unique(right[:, 1], return_index=True)
    return ys, right[idx, 0] - position
