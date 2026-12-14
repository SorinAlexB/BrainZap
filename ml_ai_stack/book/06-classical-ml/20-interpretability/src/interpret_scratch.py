"""Model-agnostic interpretation tools from scratch.

Permutation importance (Breiman 2001; Fisher, Rudin, Dominici 2019), partial
dependence and ICE curves (Friedman 2001; Goldstein et al. 2015), and exact
Shapley values of a prediction (Shapley 1953; Strumbelj and Kononenko 2014;
Lundberg and Lee 2017), computed three ways: by the subset formula, by
averaging over all orderings, and by sampling orderings.

Every function takes a `predict` callable that maps an (n, d) array to n
predictions, so the same code explains any model.
"""
from __future__ import annotations

from itertools import combinations, permutations
from math import factorial
from typing import Callable, Sequence

import numpy as np

Predict = Callable[[np.ndarray], np.ndarray]


# ---- permutation importance ---------------------------------------------------

def mse_loss(y: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean((np.asarray(y) - np.asarray(pred)) ** 2))


def permutation_importance(predict: Predict, X: np.ndarray, y: np.ndarray,
                           loss: Callable[[np.ndarray, np.ndarray], float] = mse_loss,
                           n_repeats: int = 10, groups: Sequence[Sequence[int]] | None = None,
                           seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Increase of `loss` when a feature (or group of features) is shuffled.

    Returns (mean, std) over repeats, one entry per group; by default every
    column is its own group. Columns of one group are shuffled with the same
    row permutation, so they stay consistent with each other.
    """
    X = np.asarray(X, dtype=float)
    rng = np.random.default_rng(seed)
    groups = [[j] for j in range(X.shape[1])] if groups is None else [list(g) for g in groups]
    base = loss(y, predict(X))
    scores = np.zeros((len(groups), n_repeats))
    for g, cols in enumerate(groups):
        for r in range(n_repeats):
            Xp = X.copy()
            Xp[:, cols] = X[rng.permutation(len(X))][:, cols]
            scores[g, r] = loss(y, predict(Xp)) - base
    return scores.mean(axis=1), scores.std(axis=1, ddof=1) if n_repeats > 1 else np.zeros(len(groups))


# ---- partial dependence and ICE -----------------------------------------------

def ice_curves(predict: Predict, X: np.ndarray, feature: int, grid: np.ndarray) -> np.ndarray:
    """Individual conditional expectation: row i, column g holds the prediction for
    row i of X with `feature` set to grid[g] and everything else unchanged."""
    X = np.asarray(X, dtype=float)
    out = np.empty((len(X), len(grid)))
    for g, value in enumerate(grid):
        Xg = X.copy()
        Xg[:, feature] = value
        out[:, g] = predict(Xg)
    return out


def partial_dependence(predict: Predict, X: np.ndarray, feature: int,
                       grid: np.ndarray) -> np.ndarray:
    """Partial dependence: the average of the ICE curves over the rows of X."""
    return ice_curves(predict, X, feature, grid).mean(axis=0)


def quantile_grid(x: np.ndarray, n_points: int = 10, trim: float = 0.05) -> np.ndarray:
    """Grid of evenly spaced quantiles of x between `trim` and `1 - trim`."""
    return np.quantile(x, np.linspace(trim, 1 - trim, n_points))


# ---- Shapley values ------------------------------------------------------------

def coalition_value(predict: Predict, x: np.ndarray, background: np.ndarray,
                    subset: Sequence[int]) -> float:
    """v(S): the average prediction when the features in `subset` take their values
    from x and all other features take their values from each background row in turn."""
    Z = np.array(background, dtype=float, copy=True)
    s = list(subset)
    Z[:, s] = x[s]
    return float(np.mean(predict(Z)))


def all_coalition_values(predict: Predict, x: np.ndarray, background: np.ndarray) -> dict:
    """v(S) for all 2^d subsets S (as frozensets), using one call to `predict`."""
    x = np.asarray(x, dtype=float)
    background = np.asarray(background, dtype=float)
    d, m = len(x), len(background)
    subsets = [s for k in range(d + 1) for s in combinations(range(d), k)]
    Z = np.tile(background, (len(subsets), 1))
    for i, s in enumerate(subsets):
        if s:
            Z[i * m:(i + 1) * m, list(s)] = x[list(s)]
    values = np.asarray(predict(Z), dtype=float).reshape(len(subsets), m).mean(axis=1)
    return {frozenset(s): float(v) for s, v in zip(subsets, values)}


def shapley_from_values(v: dict, d: int) -> np.ndarray:
    """Shapley values from a table of coalition values v[frozenset(S)] by the formula

        phi_j = sum over S not containing j of |S|! (d-|S|-1)! / d! * (v(S + j) - v(S)).
    """
    phi = np.zeros(d)
    for j in range(d):
        others = [i for i in range(d) if i != j]
        for k in range(d):
            weight = factorial(k) * factorial(d - k - 1) / factorial(d)
            for s in combinations(others, k):
                s = frozenset(s)
                phi[j] += weight * (v[s | {j}] - v[s])
    return phi


def shapley_exact(predict: Predict, x: np.ndarray, background: np.ndarray) -> np.ndarray:
    """Exact Shapley values of the prediction at x. Evaluates the model on
    2^d * len(background) rows, so use it for d up to about 12."""
    x = np.asarray(x, dtype=float)
    return shapley_from_values(all_coalition_values(predict, x, background), len(x))


def shapley_by_orderings(predict: Predict, x: np.ndarray, background: np.ndarray) -> np.ndarray:
    """The same values from the definition behind the formula: average, over all d!
    orderings of the features, of the change in v when feature j joins those before it."""
    x = np.asarray(x, dtype=float)
    d = len(x)
    cache: dict[frozenset, float] = {}

    def v(s: frozenset) -> float:
        if s not in cache:
            cache[s] = coalition_value(predict, x, background, sorted(s))
        return cache[s]

    phi = np.zeros(d)
    n_orders = 0
    for order in permutations(range(d)):
        n_orders += 1
        before: frozenset = frozenset()
        for j in order:
            phi[j] += v(before | {j}) - v(before)
            before = before | {j}
    return phi / n_orders


def shapley_sampled(predict: Predict, x: np.ndarray, background: np.ndarray,
                    n_orderings: int = 200, seed: int = 0, chunk: int = 100) -> np.ndarray:
    """Monte Carlo estimate: average the marginal contributions over randomly drawn
    orderings. Each ordering costs d + 1 coalition values; the estimate is unbiased
    and its error shrinks like 1 / sqrt(n_orderings). Orderings are evaluated
    `chunk` at a time in one call to `predict`."""
    x = np.asarray(x, dtype=float)
    background = np.asarray(background, dtype=float)
    d, m = len(x), len(background)
    rng = np.random.default_rng(seed)
    phi = np.zeros(d)
    done = 0
    while done < n_orderings:
        c = min(chunk, n_orderings - done)
        orders = rng.permuted(np.tile(np.arange(d), (c, 1)), axis=1)         # (c, d)
        # rank[o, j] = position of feature j in ordering o; feature j is "in" after
        # k steps exactly when rank < k
        rank = np.argsort(orders, axis=1)
        steps = np.arange(d + 1)[None, :, None]
        mask = rank[:, None, :] < steps                                        # (c, d+1, d)
        Z = np.where(mask[:, :, None, :], x, background[None, None, :, :])    # (c, d+1, m, d)
        v = np.asarray(predict(Z.reshape(-1, d)), dtype=float).reshape(c, d + 1, m).mean(axis=2)
        gains = np.diff(v, axis=1)                                             # (c, d)
        np.add.at(phi, orders.ravel(), gains.ravel())
        done += c
    return phi / n_orderings


def linear_shapley(w: np.ndarray, x: np.ndarray, background: np.ndarray) -> np.ndarray:
    """Closed form for f(x) = w @ x + b with the interventional value function:
    phi_j = w_j * (x_j - mean of feature j over the background)."""
    return np.asarray(w) * (np.asarray(x) - np.asarray(background).mean(axis=0))
