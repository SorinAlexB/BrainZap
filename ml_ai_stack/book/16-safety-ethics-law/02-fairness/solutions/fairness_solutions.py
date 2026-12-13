"""Solutions to the exercises of chapter 16.2. Written answers are in the docstrings."""
from __future__ import annotations

import numpy as np

from fairness import group_rates


def equal_opportunity_difference(y: np.ndarray, y_hat: np.ndarray, a: np.ndarray) -> float:
    """Exercise 1: max - min over groups of the true positive rate."""
    tpr = [v["tpr"] for v in group_rates(y, y_hat, a).values()]
    return float(max(tpr) - min(tpr))


def implied_fpr_gap() -> float:
    """Exercise 2 (written). Base rates 0.5 and 0.2, PPV 0.8 and TPR 0.6 in both groups.

    FPR = p/(1-p) * (1-PPV)/PPV * TPR.  Group 1: 1 * 0.25 * 0.6 = 0.15.
    Group 2: 0.25 * 0.25 * 0.6 = 0.0375.  The gap is 0.1125: the group with the
    higher base rate must have four times the false positive rate.
    """
    f = lambda p: p / (1 - p) * (1 - 0.8) / 0.8 * 0.6  # noqa: E731
    return f(0.5) - f(0.2)


def bootstrap_gap_ci(y_hat: np.ndarray, a: np.ndarray, n_boot: int = 500, seed: int = 0,
                     level: float = 0.95) -> tuple[float, float]:
    """Exercise 3: percentile bootstrap interval for the demographic parity difference (two groups).

    A 200-person subsample gives an interval about sqrt(n/200) times wider than the full test set of n decisions."""
    rng = np.random.default_rng(seed)
    n = len(y_hat)
    gaps = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        yh, g = y_hat[i], a[i]
        if len(np.unique(g)) < 2:
            continue
        gaps.append(abs(yh[g == 0].mean() - yh[g == 1].mean()))
    lo, hi = np.quantile(gaps, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def perfect_predictor_report(y: np.ndarray, a: np.ndarray) -> dict[str, float]:
    """Exercise 4: a classifier with y_hat = y has equal TPR (1), FPR (0) and PPV (1) in every group.

    This is the exception in the impossibility results: with perfect prediction
    PPV = 1 and the identity forces FPR = 0 whatever the base rates are.
    """
    r = group_rates(y, y, a)
    return {"tpr_gap": max(v["tpr"] for v in r.values()) - min(v["tpr"] for v in r.values()),
            "fpr_gap": max(v["fpr"] for v in r.values()) - min(v["fpr"] for v in r.values()),
            "ppv_gap": max(v["ppv"] for v in r.values()) - min(v["ppv"] for v in r.values())}


def class_balance(y: np.ndarray, scores: np.ndarray, a: np.ndarray) -> dict:
    """Exercise 5: per group, (mean score of the positives, mean score of the negatives).

    Kleinberg et al. call equal values across groups balance for the positive
    and negative class. A score that is calibrated within groups cannot have
    both balances unless base rates are equal or the score is perfect.
    """
    return {g: (float(scores[(a == g) & (y == 1)].mean()), float(scores[(a == g) & (y == 0)].mean()))
            for g in np.unique(a)}


def slice_audit_pairs(df, group, label, split):
    """Exercise 8: label rate of every slice in train and test side by side, flagged when they differ by more than 0.1."""
    rates = df.pivot_table(index=group, columns=split, values=label, aggfunc="mean")
    out = rates.reset_index()
    out["flag"] = (out["train"] - out["test"]).abs() > 0.1
    return out
