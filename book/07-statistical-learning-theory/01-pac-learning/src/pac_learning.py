"""PAC learning for a finite hypothesis class: bounds and a simulation that checks them.

The class used throughout is thresholds on a grid, h_t(x) = 1[x >= t] with
t in {0, 1/k, 2/k, ..., 1}, so |H| = k + 1. Inputs are x ~ Uniform[0, 1]. With
a target threshold t_star the true error of h_t is |t - t_star| (no noise), and
eta + (1 - 2 * eta) * |t - t_star| when each label is flipped with probability eta.
"""
from __future__ import annotations

import math

import numpy as np


def realizable_sample_size(h_size: int, eps: float, delta: float) -> int:
    """Smallest m with m >= (ln|H| + ln(1/delta)) / eps (finite H, realizable case)."""
    _check(h_size, eps, delta)
    return math.ceil((math.log(h_size) + math.log(1 / delta)) / eps)


def agnostic_sample_size(h_size: int, eps: float, delta: float) -> int:
    """Smallest m with m >= 2 ln(2|H|/delta) / eps^2 (finite H, agnostic case)."""
    _check(h_size, eps, delta)
    return math.ceil(2 * math.log(2 * h_size / delta) / eps**2)


def realizable_failure_bound(h_size: int, eps: float, m: int) -> float:
    """Union-bound guarantee |H| * exp(-eps * m) on P(some consistent h has error > eps)."""
    return h_size * math.exp(-eps * m)


def hoeffding_bound(m: int, eps: float) -> float:
    """Two-sided Hoeffding bound 2 exp(-2 m eps^2) for the mean of m i.i.d. values in [0, 1]."""
    return 2 * math.exp(-2 * m * eps**2)


def _check(h_size: int, eps: float, delta: float) -> None:
    if h_size < 1 or not 0 < eps < 1 or not 0 < delta < 1:
        raise ValueError("need |H| >= 1, 0 < eps < 1, 0 < delta < 1")


def threshold_grid(k: int) -> np.ndarray:
    """The k + 1 thresholds 0, 1/k, ..., 1."""
    return np.linspace(0.0, 1.0, k + 1)


def sample_thresholds(m: int, t_star: float, rng: np.random.Generator,
                      noise: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Draw m points x ~ U[0, 1] with labels 1[x >= t_star], each flipped with prob `noise`."""
    x = rng.random(m)
    y = (x >= t_star).astype(int)
    if noise > 0:
        flip = rng.random(m) < noise
        y = np.where(flip, 1 - y, y)
    return x, y


def empirical_errors(x: np.ndarray, y: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Training error of every threshold at once, in O((m + k) log m).

    h_t errs on a point x < t labelled 1 and on a point x >= t labelled 0.
    """
    order = np.argsort(x)
    xs, ys = x[order], y[order]
    ones_before = np.concatenate([[0], np.cumsum(ys)])        # ones among the first i points
    zeros_before = np.concatenate([[0], np.cumsum(1 - ys)])
    idx = np.searchsorted(xs, thresholds, side="left")         # number of points with x < t
    mistakes = ones_before[idx] + (zeros_before[-1] - zeros_before[idx])
    return mistakes / len(x)


def true_errors(thresholds: np.ndarray, t_star: float, noise: float = 0.0) -> np.ndarray:
    """Exact true error of every threshold under x ~ U[0, 1]."""
    return noise + (1 - 2 * noise) * np.abs(thresholds - t_star)


def erm(x: np.ndarray, y: np.ndarray, thresholds: np.ndarray, t_star: float,
        rule: str = "worst") -> int:
    """Index of an empirical risk minimizer.

    rule="first" returns the smallest minimizing threshold; rule="worst" returns
    the minimizer with the largest true error, an adversarial ERM that the
    PAC theorem must still cover.
    """
    emp = empirical_errors(x, y, thresholds)
    best = np.flatnonzero(emp == emp.min())
    if rule == "first":
        return int(best[0])
    if rule == "worst":
        return int(best[np.argmax(np.abs(thresholds[best] - t_star))])
    raise ValueError("rule must be 'first' or 'worst'")


def failure_rate(m: int, eps: float, k: int, t_star: float, trials: int,
                 seed: int = 0, noise: float = 0.0, rule: str = "worst") -> float:
    """Fraction of trials where the ERM's excess true error exceeds eps."""
    rng = np.random.default_rng(seed)
    grid = threshold_grid(k)
    true = true_errors(grid, t_star, noise)
    best_true = true.min()
    fails = 0
    for _ in range(trials):
        x, y = sample_thresholds(m, t_star, rng, noise)
        j = erm(x, y, grid, t_star, rule)
        fails += true[j] - best_true > eps
    return fails / trials


def exact_worst_failure(m: int, eps: float, k: int, t_star: float) -> float:
    """Exact P(the worst consistent threshold has true error > eps), realizable case.

    A grid threshold t on the left of t_star with error > eps stays consistent
    exactly when no sample falls in [t, t_star); the same holds on the right.
    Inclusion-exclusion over the two sides gives the formula.
    """
    grid = threshold_grid(k)
    bad = true_errors(grid, t_star) > eps
    left, right = grid[bad & (grid < t_star)], grid[bad & (grid > t_star)]
    g_left = t_star - left.max() if left.size else None
    g_right = right.min() - t_star if right.size else None
    p = 0.0
    if g_left is not None:
        p += (1 - g_left) ** m
    if g_right is not None:
        p += (1 - g_right) ** m
    if g_left is not None and g_right is not None:
        p -= (1 - g_left - g_right) ** m
    return p
