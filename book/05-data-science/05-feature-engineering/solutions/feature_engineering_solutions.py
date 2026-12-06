"""Reference solutions for the chapter 5.5 exercises.

Exercise 1. n_c = 3, level mean 12: (3 * 12 + 3 * 20) / (3 + 3) = 96 / 6 = 16.
A category with no training rows gets (0 + 3 * 20) / (0 + 3) = 20, the overall mean.

Exercise 2.
(a) OLS: no. Rescaling a feature rescales its coefficient by the inverse factor and
    the predictions are identical.
(b) Ridge: yes. The penalty sum(w^2) charges each coefficient in the feature's units,
    so a feature measured in millimetres is penalized differently from one in metres.
(c) k-NN: yes. Distances add squared differences across features, so the feature with
    the largest numeric range dominates.
(d) Decision tree: no. Splits depend only on the order of a feature's values, which
    any increasing transformation preserves.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class MinMaxScalerScratch:
    """x' = (x - min) / (max - min) with min and max learned in fit; optional clipping to [0, 1]."""

    def __init__(self, clip: bool = False):
        self.clip = clip

    def fit(self, X) -> "MinMaxScalerScratch":
        X = np.asarray(X, dtype=float)
        self.min_, self.max_ = X.min(axis=0), X.max(axis=0)
        rng = self.max_ - self.min_
        self.range_ = np.where(rng == 0, 1.0, rng)
        return self

    def transform(self, X) -> np.ndarray:
        out = (np.asarray(X, dtype=float) - self.min_) / self.range_
        return np.clip(out, 0, 1) if self.clip else out


def feature_cross(a, b) -> np.ndarray:
    """Joint category of two categorical arrays, as strings 'a|b'."""
    return np.array([f"{x}|{y}" for x, y in zip(a, b)])


def xor_accuracies(n: int = 1000, seed: int = 0) -> tuple[float, float]:
    """Training accuracy of logistic regression on one-hot (a, b) and on one-hot a|b, for y = a XOR b."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import OneHotEncoder

    rng = np.random.default_rng(seed)
    a, b = rng.integers(0, 2, n), rng.integers(0, 2, n)
    y = a ^ b
    separate = OneHotEncoder().fit_transform(np.column_stack([a, b]))
    crossed = OneHotEncoder().fit_transform(feature_cross(a, b).reshape(-1, 1))
    acc = []
    for X in (separate, crossed):
        acc.append(LogisticRegression(C=100.0).fit(X, y).score(X, y))
    return acc[0], acc[1]


def expanding_target_encoding(df: pd.DataFrame, key: str, target: str, time: str, m: float) -> pd.Series:
    """Encode each row with only strictly earlier rows (in `time`) of the same key, smoothed toward
    the mean of all strictly earlier targets. Returns a Series aligned with df's index."""
    d = df.sort_values(time, kind="stable")
    t, y = d[time], d[target].astype(float)

    # Totals over all earlier timestamps (rows sharing a timestamp do not see each other).
    per_time = y.groupby(t).agg(["sum", "count"])
    before = per_time.cumsum() - per_time                      # strictly earlier timestamps
    prior_sum = t.map(before["sum"])
    prior_cnt = t.map(before["count"])
    prior = (prior_sum / prior_cnt).fillna(0.0)

    # Same idea within each key.
    per_key_time = y.groupby([d[key], t]).agg(["sum", "count"])
    key_before = per_key_time.groupby(level=0).cumsum() - per_key_time
    idx = pd.MultiIndex.from_arrays([d[key], t])
    s = key_before["sum"].reindex(idx).to_numpy()
    c = key_before["count"].reindex(idx).to_numpy()
    enc = (s + m * prior.to_numpy()) / (c + m)
    return pd.Series(enc, index=d.index).reindex(df.index)


def robust_scale(train, x):
    """Exercise 6: (x - median) / IQR with both statistics learned on the training values."""
    train = np.asarray(train, dtype=float)
    q1, med, q3 = np.quantile(train, [0.25, 0.5, 0.75])
    return (np.asarray(x, dtype=float) - med) / (q3 - q1)
