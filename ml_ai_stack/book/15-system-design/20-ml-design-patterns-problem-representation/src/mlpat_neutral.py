"""Neutral Class pattern: arbitrary labels, rater disagreement, scale bucketing (chapter 15.20)."""
from __future__ import annotations

import numpy as np


def make_arbitrary_region(n: int, seed: int = 0) -> dict[str, np.ndarray]:
    """One feature u ~ U(0, 1). Rows with u < 0.1 are always A, rows with u >= 0.9 always B, and the
    80% in the middle get an arbitrary coin-flip A or B. The neutral label marks the middle."""
    rng = np.random.default_rng(seed)
    u = rng.uniform(0, 1, n)
    coin = rng.integers(0, 2, n)                      # 0 = A, 1 = B
    binary = np.where(u < 0.1, 0, np.where(u >= 0.9, 1, coin))
    three = np.where(u < 0.1, 0, np.where(u >= 0.9, 1, 2))
    return {"u": u, "binary": binary, "three": three}


def binary_accuracy_cap(frac_always_a: float, frac_always_b: float) -> float:
    """Best possible accuracy against the binary labels: always-A and always-B rows are right,
    the arbitrary rest is a fair coin flip whatever the model says."""
    return frac_always_a + frac_always_b + 0.5 * (1 - frac_always_a - frac_always_b)


def threshold_labels(score: np.ndarray, low: float, high: float) -> np.ndarray:
    """0 below `low`, 2 (neutral) between `low` and `high`, 1 at or above `high`."""
    return np.where(score < low, 0, np.where(score >= high, 1, 2))


def likert_to_classes(score: np.ndarray, edges: tuple[float, float] = (4.0, 7.0)) -> np.ndarray:
    """Bucket a 1-10 rating into negative (0), neutral (1), positive (2): <= edges[0], in between, >= edges[1]."""
    return np.where(score <= edges[0], 0, np.where(score >= edges[1], 2, 1))


def make_contested_items(n: int, seed: int = 0) -> dict[str, np.ndarray]:
    """Three kinds of item, told apart by a feature `kind` (0, 1, 2) that the model sees.

    kind 0: clear A (all five raters say A); kind 1: contested (raters split about 50/50);
    kind 2: unanimous but unpredictable (all five say A or all say B, by a coin flip the model cannot see).
    """
    rng = np.random.default_rng(seed)
    kind = rng.integers(0, 3, n)
    votes_a = np.where(kind == 0, 5, np.where(kind == 1, rng.binomial(5, 0.5, n), 5 * rng.integers(0, 2, n)))
    return {"kind": kind, "votes_a": votes_a}


def majority_label(votes_a: np.ndarray, n_raters: int = 5) -> np.ndarray:
    """0 = A if most raters said A, otherwise 1 = B (ties cannot happen with an odd number of raters)."""
    return (votes_a * 2 < n_raters).astype(int)


def agreement_weight(votes_a: np.ndarray, n_raters: int = 5) -> np.ndarray:
    """Weight in [0, 1]: |2 share - 1|. Unanimous items weigh 1, a 50/50 split weighs about 0."""
    return np.abs(2 * votes_a / n_raters - 1)


def neutral_label(votes_a: np.ndarray, n_raters: int = 5, min_votes: int = 4) -> np.ndarray:
    """0 = A when at least `min_votes` raters say A, 1 = B when at least `min_votes` say B, otherwise 2 (neutral)."""
    return np.where(votes_a >= min_votes, 0, np.where(n_raters - votes_a >= min_votes, 1, 2))
