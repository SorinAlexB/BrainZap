"""Reference solutions for the chapter 7.2 exercises.

Exercise 1 (rectangles, no 5 points shattered). Given 5 points, pick one
leftmost, one rightmost, one lowest and one highest point; that is at most 4
points, so some point p is none of them. Label the chosen extreme points 1
and p as 0. Any rectangle containing the extremes contains their bounding box,
which contains p. So VCdim = 4.

Exercise 2 (two intervals). A labelling is realizable iff its 1s form at most
two contiguous blocks in sorted order. Four points: any 0/1 string of length
4 has at most two blocks of 1s. Five points: 10101 has three blocks. In general
k intervals shatter 2k points (at most k blocks of 1s in a string of length 2k)
and not 2k + 1 (alternate 1010...1 has k + 1 blocks), so VCdim = 2k.

Exercise 3 (monotone). g(m) = ln(e m / d) / m has derivative
(1 - ln(e m / d)) / m^2 = -ln(m / d) / m^2 <= 0 for m >= d, and
ln(1/delta)/(2m) also decreases, so the bound decreases for m >= d. For
d = 3, delta = 0.05: eps = 0.1 needs m = 7197 and eps = 0.05 needs
m = 33035, a factor of about 4.6: 1/eps^2 times a slowly growing log factor.

Exercise 4. The largest ratio for 1 <= d <= m <= 60 is 2/e = 0.736 (at m = d = 1).
For d = 10 the Sauer-Shelah count is 0.59 * 2^m at m = 20, 1.2e-5 * 2^m at
m = 50 and 1.5e-17 * 2^m at m = 100.

Exercise 5 (no contradiction). The fundamental theorem says a class with
infinite VC dimension is not PAC learnable, so sin(theta x) is not, even
with one parameter: for any sample size some distribution (one supported on
points like 10^-i) defeats every learner. Parameter count is not capacity.
"""
from __future__ import annotations

import math

import numpy as np

from vc_dimension import vc_generalization_bound


def rectangle_realizable(X: np.ndarray, y: np.ndarray) -> bool:
    """Realizable iff the bounding box of the positives contains no negative."""
    X = np.asarray(X, dtype=float)
    if not np.any(y == 1):
        return True
    lo, hi = X[y == 1].min(axis=0), X[y == 1].max(axis=0)
    inside = np.all((X >= lo) & (X <= hi), axis=1)
    return bool(np.all(y[inside] == 1))


def two_intervals_realizable(x: np.ndarray, y: np.ndarray) -> bool:
    """Realizable iff the labels, sorted by x, contain at most two blocks of 1s (distinct x)."""
    ys = np.asarray(y)[np.argsort(x)]
    blocks = int(ys[0] == 1) + int(np.sum((ys[1:] == 1) & (ys[:-1] == 0)))
    return blocks <= 2


def vc_sample_size(d: int, eps: float, delta: float) -> int:
    """Smallest m >= d with vc_generalization_bound(m, d, delta) <= eps."""
    lo, hi = d, d
    while vc_generalization_bound(hi, d, delta) > eps:
        lo, hi = hi, hi * 2
    while lo < hi:  # invariant: bound(hi) <= eps
        mid = (lo + hi) // 2
        if vc_generalization_bound(mid, d, delta) <= eps:
            hi = mid
        else:
            lo = mid + 1
    return hi


def sauer_ratio(m: int, d: int) -> float:
    """sum_{i<=d} C(m, i) divided by (e m / d)^d."""
    return sum(math.comb(m, i) for i in range(d + 1)) / (math.e * m / d) ** d


def sauer_fraction_of_2m(m: int, d: int) -> float:
    """sum_{i<=d} C(m, i) / 2^m: the Sauer-Shelah count as a fraction of all labellings."""
    return sum(math.comb(m, i) for i in range(d + 1)) / 2**m


def sin_theta_for(labels) -> float:
    """theta = pi (1 + sum_i (1 - y_i) 10^i), labels indexed i = 1..m."""
    return math.pi * (1 + sum((1 - yi) * 10**i for i, yi in enumerate(labels, start=1)))


def sin_labels(theta: float, x: np.ndarray) -> np.ndarray:
    """1[sin(theta x) > 0]."""
    return (np.sin(theta * np.asarray(x)) > 0).astype(int)
