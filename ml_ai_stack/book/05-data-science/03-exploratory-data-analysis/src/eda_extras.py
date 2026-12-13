"""Data types, weighted location, spread ratios, frequency tables and rank correlation (chapter 5.3 extension)."""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from pandas.api.types import CategoricalDtype


def to_ordered(values: pd.Series, order: list[str]) -> tuple[pd.Series, list]:
    """Convert to an ordered categorical with the given order.

    Values outside `order` become NaN (instead of relying on a deprecated implicit conversion);
    the second return value lists those unseen values.
    """
    values = pd.Series(values)
    unseen = sorted(set(values.dropna()) - set(order))
    clean = values.where(values.isin(order))
    return clean.astype(CategoricalDtype(order, ordered=True)), unseen


def weighted_mean(x, w) -> float:
    """sum(w x) / sum(w)."""
    x, w = np.asarray(x, float), np.asarray(w, float)
    return float((w * x).sum() / w.sum())


def weighted_quantile(x, w, q: float) -> float:
    """Smallest value whose cumulative weight reaches q * total weight (inverse of the weighted CDF)."""
    x, w = np.asarray(x, float), np.asarray(w, float)
    order = np.argsort(x, kind="stable")
    xs, cw = x[order], np.cumsum(w[order])
    i = int(np.searchsorted(cw, q * cw[-1] - 1e-12 * cw[-1]))
    return float(xs[min(i, len(xs) - 1)])


def weighted_median(x, w) -> float:
    """Weighted median; when the cumulative weight hits exactly half, average the two neighbours.

    With integer weights this equals the ordinary median of the data with each row repeated w times.
    """
    x, w = np.asarray(x, float), np.asarray(w, float)
    order = np.argsort(x, kind="stable")
    xs, cw = x[order], np.cumsum(w[order])
    half = cw[-1] / 2
    i = int(np.searchsorted(cw, half - 1e-12 * cw[-1]))
    if abs(cw[i] - half) <= 1e-12 * cw[-1] and i + 1 < len(xs):
        return float((xs[i] + xs[i + 1]) / 2)
    return float(xs[i])


def mean_abs_dev(x) -> float:
    """(1/n) sum |x_i - mean|."""
    x = np.asarray(x, float)
    return float(np.abs(x - x.mean()).mean())


def median_abs_dev(x, scaled: bool = False) -> float:
    """Median of |x_i - median|; scaled=True multiplies by 1.4826 so that it estimates sigma for normal data."""
    x = np.asarray(x, float)
    m = float(np.median(np.abs(x - np.median(x))))
    return 1.4826 * m if scaled else m


def trimmed_std(x, proportion: float = 0.1) -> float:
    """Standard deviation after dropping `proportion` of the points from each end."""
    x = np.sort(np.asarray(x, float))
    k = int(len(x) * proportion)
    return float(x[k:len(x) - k].std(ddof=1))


def frequency_table(x, bins, kind: str = "width") -> pd.DataFrame:
    """Counts per bin, keeping empty bins. kind="width": `bins` is an int or edges list for pd.cut;
    kind="count": `bins` is the number of equal-count bins for pd.qcut."""
    s = pd.Series(x)
    cut = pd.cut(s, bins) if kind == "width" else pd.qcut(s, bins)
    counts = cut.value_counts(sort=False)
    return pd.DataFrame({"bin": counts.index.astype(str), "count": counts.values})


def modes(x) -> list:
    """All most frequent values (ties return every one), sorted."""
    return sorted(pd.Series(x).mode().tolist())


def kendall_tau(x, y) -> float:
    """Kendall's tau-a (no ties assumed): (concordant - discordant pairs) / C(n, 2). O(n^2)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    s = 0
    for i, j in combinations(range(len(x)), 2):
        s += np.sign((x[i] - x[j]) * (y[i] - y[j]))
    n = len(x)
    return float(s / (n * (n - 1) / 2))


def permutation_null_of_r(n: int, n_perm: int = 5000, seed: int = 0) -> np.ndarray:
    """Pearson r between two *independent* normal columns of length n, many times."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n_perm, n))
    b = rng.normal(size=(n_perm, n))
    a -= a.mean(axis=1, keepdims=True)
    b -= b.mean(axis=1, keepdims=True)
    return (a * b).sum(axis=1) / np.sqrt((a ** 2).sum(axis=1) * (b ** 2).sum(axis=1))
