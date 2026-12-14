"""Chapter 5.3: the summary statistics of exploratory data analysis, from scratch.

Plain Python on lists of numbers, so every formula is visible. The tests compare
each one with NumPy, SciPy, or pandas.
"""
from __future__ import annotations

import math
from collections.abc import Sequence


def mean(x: Sequence[float]) -> float:
    """Arithmetic mean: sum divided by count."""
    if not x:
        raise ValueError("mean of empty data")
    return sum(x) / len(x)


def quantile(x: Sequence[float], p: float) -> float:
    """p-quantile with linear interpolation between order statistics (NumPy's default method).

    Sort the data, go to position h = (n - 1) * p, and interpolate between the
    values at floor(h) and floor(h) + 1.
    """
    if not 0 <= p <= 1:
        raise ValueError("p must be in [0, 1]")
    s = sorted(x)
    h = (len(s) - 1) * p
    lo = math.floor(h)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (h - lo) * (s[hi] - s[lo])


def median(x: Sequence[float]) -> float:
    """The 0.5-quantile: the middle value, or the average of the two middle values."""
    return quantile(x, 0.5)


def trimmed_mean(x: Sequence[float], proportion: float) -> float:
    """Mean after dropping floor(proportion * n) values from each end (as scipy.stats.trim_mean)."""
    s = sorted(x)
    k = int(proportion * len(s))
    return mean(s[k:len(s) - k])


def variance(x: Sequence[float], ddof: int = 1) -> float:
    """Sum of squared deviations from the mean divided by n - ddof (ddof=1: sample variance)."""
    m = mean(x)
    return sum((v - m) ** 2 for v in x) / (len(x) - ddof)


def std(x: Sequence[float], ddof: int = 1) -> float:
    """Square root of the variance."""
    return math.sqrt(variance(x, ddof))


def mad(x: Sequence[float]) -> float:
    """Median absolute deviation from the median (unscaled)."""
    m = median(x)
    return median([abs(v - m) for v in x])


def iqr(x: Sequence[float]) -> float:
    """Interquartile range Q3 - Q1."""
    return quantile(x, 0.75) - quantile(x, 0.25)


def skewness(x: Sequence[float]) -> float:
    """Sample skewness g1 = m3 / m2^1.5 with central moments m_k = mean((x - mean)^k)."""
    m = mean(x)
    m2 = sum((v - m) ** 2 for v in x) / len(x)
    m3 = sum((v - m) ** 3 for v in x) / len(x)
    return m3 / m2 ** 1.5


def pearson(x: Sequence[float], y: Sequence[float]) -> float:
    """Pearson correlation: covariance divided by the product of standard deviations."""
    if len(x) != len(y):
        raise ValueError("x and y must have the same length")
    mx, my = mean(x), mean(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    return sxy / math.sqrt(sxx * syy)


def rank(x: Sequence[float]) -> list[float]:
    """Ranks 1..n; tied values share the average of the ranks they span."""
    order = sorted(range(len(x)), key=lambda i: x[i])
    ranks = [0.0] * len(x)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1                       # positions i..j hold ranks i+1..j+1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman's rank correlation: Pearson correlation of the ranks."""
    return pearson(rank(x), rank(y))


def histogram(x: Sequence[float], bins: int) -> tuple[list[int], list[float]]:
    """Counts in `bins` equal-width bins over [min, max]; the last bin includes max (as numpy.histogram)."""
    lo, hi = min(x), max(x)
    width = (hi - lo) / bins
    edges = [lo + i * width for i in range(bins)] + [hi]
    counts = [0] * bins
    for v in x:
        i = int((v - lo) / width) if width > 0 else 0
        counts[min(i, bins - 1)] += 1
    return counts, edges


def describe(x: Sequence[float]) -> dict[str, float]:
    """The numbers to look at first for one numeric column."""
    return {"n": len(x), "mean": mean(x), "std": std(x), "min": min(x), "q1": quantile(x, 0.25),
            "median": median(x), "q3": quantile(x, 0.75), "max": max(x), "skew": skewness(x)}


ANSCOMBE = {
    "x123": [10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5],
    "y1": [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68],
    "y2": [9.14, 8.14, 8.74, 8.77, 9.26, 8.10, 6.13, 3.10, 9.13, 7.26, 4.74],
    "y3": [7.46, 6.77, 12.74, 7.11, 7.81, 8.84, 6.08, 5.39, 8.15, 6.42, 5.73],
    "x4": [8, 8, 8, 8, 8, 8, 8, 19, 8, 8, 8],
    "y4": [6.58, 5.76, 7.71, 8.84, 8.47, 7.04, 5.25, 12.50, 5.56, 7.91, 6.89],
}
