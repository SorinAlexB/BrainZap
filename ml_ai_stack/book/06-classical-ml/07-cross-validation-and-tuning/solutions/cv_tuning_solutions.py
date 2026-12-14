"""Reference solutions for the chapter 6.7 exercises.

Exercise 1 (answers). A 4 x 5 grid has 20 candidates; with 5-fold CV that is
100 fits, plus 1 refit of the winner on the whole training set: 101. Nested CV
with 5 outer folds runs that whole search in each outer fold: 5 * 101 = 505
fits. If you then also tune on all the data to get the model you ship, add
another 101: 606. The cost of nested CV is why it is used mainly when data are
too few to set aside a test set.

Exercise 4 (answer). The two models are scored on the same folds, so a fold
that is hard for one is usually hard for the other. The fold-to-fold variation
they share cancels in the per-fold differences, so the SE of the mean
difference is smaller than what two separate SEs suggest. The SE is still only
a rough guide, because fold scores are correlated (Bengio and Grandvalet 2004).

Exercise 5 (answer). The best of m estimates is the maximum of m noisy numbers,
so its expectation is above the common true value whenever m > 1, and the gap
grows with m (slowly, roughly like the standard error times sqrt(2 ln m) for
large m) and shrinks as the validation set grows (the standard error falls like
1/sqrt(n)).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import binom


def count_fits(n_candidates: int, k: int, refit: bool = True, outer_folds: int | None = None) -> int:
    """Exercise 1: number of model fits for a search, optionally wrapped in nested CV."""
    one_search = n_candidates * k + (1 if refit else 0)
    return one_search if outer_folds is None else outer_folds * one_search


def group_kfold_indices(groups, k: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Exercise 2: k folds in which every group's rows share one fold.

    Greedy balancing: take groups from largest to smallest and put each into
    the fold with the fewest rows so far (scikit-learn's GroupKFold rule).
    """
    groups = np.asarray(groups)
    unique, group_idx = np.unique(groups, return_inverse=True)
    if k > len(unique):
        raise ValueError("k is larger than the number of groups")
    sizes = np.bincount(group_idx)
    order = np.argsort(sizes, kind="stable")[::-1]
    load = np.zeros(k)
    fold_of_group = np.zeros(len(unique), dtype=int)
    for g in order:
        f = int(np.argmin(load))
        load[f] += sizes[g]
        fold_of_group[g] = f
    fold = fold_of_group[group_idx]
    idx = np.arange(len(groups))
    return [(idx[fold != f], idx[fold == f]) for f in range(k)]


def expanding_window_splits(n: int, n_splits: int, test_size: int | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
    """Exercise 3: forward-chaining splits; each test block follows all of its training rows.

    The last n_splits blocks of `test_size` rows are the test folds (default
    test_size = n // (n_splits + 1)); each trains on every row before its block.
    """
    test_size = n // (n_splits + 1) if test_size is None else test_size
    if test_size * n_splits >= n:
        raise ValueError("not enough rows for a training set")
    out = []
    for i in range(n_splits):
        start = n - (n_splits - i) * test_size
        out.append((np.arange(start), np.arange(start, start + test_size)))
    return out


def paired_fold_difference(scores_a, scores_b) -> tuple[float, float, float]:
    """Exercise 4: (mean of a - b, SE of the paired differences, SE if a and b were treated as independent)."""
    a, b = np.asarray(scores_a, float), np.asarray(scores_b, float)
    k = len(a)
    d = a - b
    se_paired = d.std(ddof=1) / math.sqrt(k)
    se_unpaired = math.sqrt(a.var(ddof=1) / k + b.var(ddof=1) / k)
    return float(d.mean()), float(se_paired), float(se_unpaired)


def winners_curse_simulated(m: int, n_val: int, p: float, reps: int, seed: int) -> float:
    """Exercise 5: average optimism (best measured accuracy minus p) of picking the best of m equal models."""
    rng = np.random.default_rng(seed)
    measured = rng.binomial(n_val, p, size=(reps, m)) / n_val
    return float(measured.max(axis=1).mean() - p)


def winners_curse_exact(m: int, n_val: int, p: float) -> float:
    """Exercise 5: the same optimism computed exactly.

    For independent counts with CDF F, P(max <= c) = F(c)^m, so
    E[max] = sum_c c * (F(c)^m - F(c - 1)^m).
    """
    c = np.arange(n_val + 1)
    F = binom.cdf(c, n_val, p)
    F_prev = np.concatenate([[0.0], F[:-1]])
    e_max = np.sum(c / n_val * (F ** m - F_prev ** m))
    return float(e_max - p)


# Exercise 6 -----------------------------------------------------------------

def compare_equal_trials(X, y, n_trials: int, seeds, families=("logreg", "knn", "rf", "gb")) -> dict[str, float]:
    """Exercise 6. Mean best CV error of each strategy when both run exactly `n_trials` trials.

    Written answer: with equal trial counts the random search spends whatever cost its random draws
    cost, while the frugal search spends far less per trial, so it gets the same number of looks at
    a fraction of the budget; equal cost is the fair comparison because cost (time) is what you pay."""
    from tiny_automl import automl
    big = 10 ** 9
    out = {}
    for strategy in ("random", "frugal"):
        errs = [automl(X, y, big, strategy, s, max_fits=n_trials, families=tuple(families)).best.error
                for s in seeds]
        out[strategy] = float(np.mean(errs))
    return out
