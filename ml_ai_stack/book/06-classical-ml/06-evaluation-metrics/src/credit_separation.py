"""Gini (accuracy ratio) and the KS separation statistic, the two numbers credit teams report (chapter 6.6, step 3b)."""
from __future__ import annotations

import numpy as np

from metrics_scratch import roc_auc_rank


def gini(y_true, score) -> float:
    """Gini = 2 * AUC - 1. 0 is a random ranking, 1 a perfect one, negative a reversed one."""
    return 2.0 * roc_auc_rank(y_true, score) - 1.0


def ks_statistic(y_true, score) -> tuple[float, float]:
    """The largest gap between the cumulative score distributions of the positives ('bads') and the negatives ('goods').
    Returns (KS, the score at which the gap is largest). Computed by sweeping the sorted distinct scores."""
    y = np.asarray(y_true).astype(int)
    s = np.asarray(score, dtype=float)
    cuts = np.unique(s)
    pos, neg = np.sort(s[y == 1]), np.sort(s[y == 0])
    cdf_pos = np.searchsorted(pos, cuts, side="right") / len(pos)
    cdf_neg = np.searchsorted(neg, cuts, side="right") / len(neg)
    gap = np.abs(cdf_pos - cdf_neg)
    i = int(np.argmax(gap))
    return float(gap[i]), float(cuts[i])
