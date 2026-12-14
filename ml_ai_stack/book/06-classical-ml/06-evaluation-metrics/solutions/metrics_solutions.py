"""Reference solutions for the chapter 6.6 exercises.

Exercise 2 (answers). AUC depends only on the order of the scores, so any
strictly increasing transform (exp, a sigmoid, multiplying by 3) leaves it
unchanged. Negating the scores reverses every positive-negative comparison,
turning wins into losses (ties stay ties), so AUC(-s) = 1 - AUC(s). An AUC
of 0.3 is therefore a useful model with its sign flipped.
"""
from __future__ import annotations

import numpy as np

from metrics_scratch import binary_counts, precision_recall_fbeta, roc_auc_rank


def precision_from_rates(recall: float, fpr: float, prevalence: float) -> float:
    """Exercise 1: precision implied by recall, false-positive rate and prevalence (Bayes' rule)."""
    tp = recall * prevalence
    fp = fpr * (1 - prevalence)
    return tp / (tp + fp)


def auc_symmetries(y, score) -> tuple[float, float, float]:
    """Exercise 2: (AUC(s), AUC(exp(s)), AUC(-s))."""
    s = np.asarray(score, float)
    return roc_auc_rank(y, s), roc_auc_rank(y, np.exp(s)), roc_auc_rank(y, -s)


def threshold_for_recall(y, score, target: float) -> tuple[float, float, float]:
    """Exercise 3: the highest threshold t with recall(score >= t) >= target.

    Returns (t, recall, precision) at that threshold. Lowering the threshold can
    only add flagged cases, so recall is monotone in t and the highest such t
    gives the best precision among thresholds that meet the recall target.
    """
    y = np.asarray(y)
    s = np.asarray(score, float)
    for t in np.unique(s)[::-1]:
        prec, rec, _ = precision_recall_fbeta(y, (s >= t).astype(int))
        if rec >= target:
            return float(t), rec, prec
    raise ValueError("target recall is not reachable")


def best_threshold_by_cost(y, p, c_fp: float, c_fn: float) -> tuple[float, float]:
    """Exercise 4: (threshold, total cost) minimizing c_fp*FP + c_fn*FN over all distinct scores."""
    y = np.asarray(y)
    p = np.asarray(p, float)
    best = (np.inf, np.inf)
    for t in np.r_[np.unique(p), np.inf]:
        tp, fp, fn, _ = binary_counts(y, (p >= t).astype(int))
        cost = c_fp * fp + c_fn * fn
        if cost < best[1]:
            best = (float(t), float(cost))
    return best


def bootstrap_auc_ci(y, score, n_boot: int = 1000, level: float = 0.95, seed: int = 0,
                     score_b=None) -> tuple[float, float]:
    """Exercise 5: percentile bootstrap interval for AUC, or for AUC(score) - AUC(score_b).

    Resample examples with replacement; with score_b given, both models are
    scored on the same resample (a paired bootstrap), which cancels the shared
    noise of "which examples happened to be in the test set".
    """
    y = np.asarray(y)
    s = np.asarray(score, float)
    sb = None if score_b is None else np.asarray(score_b, float)
    rng = np.random.default_rng(seed)
    n = len(y)
    stats = []
    while len(stats) < n_boot:
        idx = rng.integers(0, n, n)
        yy = y[idx]
        if yy.min() == yy.max():
            continue                      # AUC needs both classes
        v = roc_auc_rank(yy, s[idx])
        if sb is not None:
            v -= roc_auc_rank(yy, sb[idx])
        stats.append(v)
    a = (1 - level) / 2
    lo, hi = np.quantile(stats, [a, 1 - a])
    return float(lo), float(hi)


def seasonal_naive_mae(y, season):
    """Exercise 6: MAE of predicting each value by the value `season` steps earlier."""
    import numpy as np

    y = np.asarray(y, dtype=float)
    return float(np.mean(np.abs(y[season:] - y[:-season])))
