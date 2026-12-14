"""Scaling choices, power transforms and list-valued columns (chapter 5.5, Step 8)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip each column to the [lower, upper] quantiles learned on the training rows."""

    def __init__(self, lower: float = 0.01, upper: float = 0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.quantile(X, self.lower, axis=0)
        self.hi_ = np.quantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)


def make_skewed_task(n: int = 3000, seed: int = 0, glitch_rate: float = 0.01) -> pd.DataFrame:
    """Spend depends on log(income); income is lognormal and a few rows hold sensor glitches (x1000)."""
    rng = np.random.default_rng(seed)
    income = np.exp(rng.normal(10.5, 0.8, n))
    y = 3.0 * np.log(income) + rng.normal(0, 1.0, n)
    income = income * np.where(rng.random(n) < glitch_rate, 1000.0, 1.0)
    return pd.DataFrame({"income": income, "y": y})


def make_tag_task(n: int = 3000, seed: int = 0, vocab_size: int = 12):
    """Each row has a list of 0..6 tags (a list-valued column); the target depends on which tags are present."""
    rng = np.random.default_rng(seed)
    vocab = [f"t{i}" for i in range(vocab_size)]
    effect = np.linspace(-2.0, 2.0, vocab_size)
    rng.shuffle(effect)
    lists, y = [], np.empty(n)
    for i in range(n):
        k = int(rng.integers(0, 7))
        tags = list(rng.choice(vocab, size=k, replace=False)) if k else []
        lists.append(tags)
        y[i] = sum(effect[vocab.index(t)] for t in tags) + rng.normal(0, 0.5)
    return lists, y, vocab


def multi_hot(lists, vocab) -> np.ndarray:
    """One column per vocabulary entry: 1 if the tag is in the row's list. Unknown tags are ignored."""
    index = {t: j for j, t in enumerate(vocab)}
    out = np.zeros((len(lists), len(vocab)))
    for i, tags in enumerate(lists):
        for t in tags:
            if t in index:
                out[i, index[t]] = 1.0
    return out


def list_length(lists) -> np.ndarray:
    """A single numeric summary of a list-valued column: how many items it holds."""
    return np.array([[len(t)] for t in lists], dtype=float)


# ------------------------------------------------------------------ why scaling speeds up gradient descent
def make_two_scale(n: int = 500, seed: int = 0):
    """Two unrelated features, one on a scale of about 1 and one of about 1,000, and a target built from both."""
    rng = np.random.default_rng(seed)
    X = np.c_[rng.normal(0, 1, n), rng.normal(0, 1000, n)]
    y = X @ np.array([2.0, 0.003]) + rng.normal(0, 0.1, n)
    return X, y


def condition_number(X: np.ndarray) -> float:
    """Ratio of the largest to the smallest eigenvalue of X'X / n (with a column of ones added for the intercept)."""
    A = np.c_[np.ones(len(X)), X]
    ev = np.linalg.eigvalsh(A.T @ A / len(A))
    return float(ev[-1] / ev[0])


def gd_iterations(X: np.ndarray, y: np.ndarray, rel_tol: float = 1e-3, max_iter: int = 200_000) -> int:
    """Plain gradient descent on the mean squared error (with intercept), at the largest stable step 1 / L where L
    is the largest eigenvalue of X'X / n. Returns the number of steps until the loss is within `rel_tol` (relative)
    of the loss at the exact least-squares solution; max_iter if it never gets there."""
    A = np.c_[np.ones(len(X)), X]
    H = A.T @ A / len(A)
    lr = 1.0 / np.linalg.eigvalsh(H)[-1]
    w_star = np.linalg.lstsq(A, y, rcond=None)[0]
    best = float(np.mean((A @ w_star - y) ** 2))
    w = np.zeros(A.shape[1])
    for t in range(max_iter):
        loss = float(np.mean((A @ w - y) ** 2))
        if loss <= best * (1 + rel_tol):
            return t
        w -= lr * (A.T @ (A @ w - y) / len(A))
    return max_iter


def ridge_shrinkage(X: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    """Ridge coefficient divided by the least-squares coefficient, per feature (1 means not shrunk)."""
    Xc, yc = X - X.mean(0), y - y.mean()
    ols = np.linalg.solve(Xc.T @ Xc, Xc.T @ yc)
    ridge = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X.shape[1]), Xc.T @ yc)
    return ridge / ols


# ------------------------------------------------------------------ clip-scale and distribution checks
def clip_scale(x, lo: float, hi: float) -> np.ndarray:
    """Domain bounds, then a linear map of [lo, hi] to [-1, 1], then clip: values outside the domain end at -1 or 1."""
    x = np.asarray(x, dtype=float)
    return np.clip(2.0 * (x - lo) / (hi - lo) - 1.0, -1.0, 1.0)


def minmax_scale(x_train, x):
    lo, hi = np.min(x_train), np.max(x_train)
    return 2.0 * (np.asarray(x, dtype=float) - lo) / (hi - lo) - 1.0


def make_skewed_column(n: int = 5000, seed: int = 0) -> np.ndarray:
    """A right-skewed positive column (lognormal) with a few extreme but valid values (a handful of very large orders)."""
    rng = np.random.default_rng(seed)
    x = np.exp(rng.normal(3.0, 0.6, n))
    x[:5] = [900.0, 1500.0, 2500.0, 4000.0, 6000.0]
    return x


# ------------------------------------------------------------------ power transforms from scratch
def boxcox_transform(x, lam: float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return np.log(x) if abs(lam) < 1e-12 else (x ** lam - 1.0) / lam


def boxcox_profile_loglik(x, lam: float) -> float:
    """Log-likelihood of a normal model for the transformed data, with the Jacobian term (lam - 1) * sum(log x)."""
    x = np.asarray(x, dtype=float)
    z = boxcox_transform(x, lam)
    return float(-0.5 * len(x) * np.log(z.var()) + (lam - 1.0) * np.log(x).sum())


def boxcox_lambda(x, grid=None) -> float:
    """The lambda on a grid (default -2 to 2 in steps of 0.01) with the largest profile log-likelihood."""
    grid = np.arange(-2.0, 2.0001, 0.01) if grid is None else grid
    return float(grid[int(np.argmax([boxcox_profile_loglik(x, g) for g in grid]))])


def ecdf_transform(x_train, x) -> np.ndarray:
    """Histogram equalization: the share of training values at or below x (an empirical CDF), in [0, 1]."""
    s = np.sort(np.asarray(x_train, dtype=float))
    return np.searchsorted(s, np.asarray(x, dtype=float), side="right") / len(s)


def ks_to_uniform(u) -> float:
    """Largest gap between the empirical CDF of u and the straight line of a uniform distribution."""
    u = np.sort(np.asarray(u, dtype=float))
    n = len(u)
    return float(max(np.max(np.arange(1, n + 1) / n - u), np.max(u - np.arange(0, n) / n)))


# ------------------------------------------------------------------ list-valued columns
def bulk_stats(lists) -> np.ndarray:
    """count, mean, median, min, max of each numeric list (NaN for an empty list, except the count)."""
    out = []
    for v in lists:
        v = np.asarray(v, dtype=float)
        out.append([len(v), v.mean(), np.median(v), v.min(), v.max()] if len(v) else [0, np.nan, np.nan, np.nan, np.nan])
    return np.array(out)


def percentile_features(lists, qs=(10, 50, 90)) -> np.ndarray:
    return np.array([np.percentile(v, qs) if len(v) else [np.nan] * len(qs) for v in lists])


def last_n(values, n: int, pad=np.nan) -> np.ndarray:
    """The last n values of one list, left-padded with `pad` when it is shorter (the most recent value is last)."""
    values = list(values)[-n:]
    return np.array([pad] * (n - len(values)) + values, dtype=float)


def count_encode(lists, vocab) -> np.ndarray:
    """How many times each vocabulary item occurs in each list."""
    index = {t: j for j, t in enumerate(vocab)}
    out = np.zeros((len(lists), len(vocab)))
    for i, tags in enumerate(lists):
        for t in tags:
            if t in index:
                out[i, index[t]] += 1.0
    return out


def relative_frequency(lists, vocab) -> np.ndarray:
    """count_encode divided by the list length (rows of an empty list stay 0)."""
    c = count_encode(lists, vocab)
    n = np.maximum(c.sum(axis=1, keepdims=True), 1.0)
    return c / n


# ------------------------------------------------------------------ one feature, two representations (rating)
def make_rating_task(n: int = 3000, seed: int = 0):
    """A rating 1-5 whose effect on the target is flat-ish for 1-3 (a slow rise of 0.4 per star) and a jump of 3 for 4-5, and a clipped distance whose effect
    flattens beyond 10 km while a 'nearby' band (under 1 km) has its own jump."""
    rng = np.random.default_rng(seed)
    rating = rng.integers(1, 6, n)
    dist = np.exp(rng.normal(1.2, 1.0, n))
    y_rating = 3.0 * (rating >= 4) + 0.4 * rating + rng.normal(0, 0.5, n)
    y_dist = 2.0 * (dist < 1.0) - 0.15 * np.minimum(dist, 10.0) + rng.normal(0, 0.5, n)
    return rating, dist, y_rating, y_dist
