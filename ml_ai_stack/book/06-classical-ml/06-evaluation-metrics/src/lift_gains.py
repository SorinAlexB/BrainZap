"""Gains curves, lift tables, budget cut-offs and a simple uplift table (chapter 6.6)."""
from __future__ import annotations

import numpy as np


def _order(score: np.ndarray) -> np.ndarray:
    """Indices that sort by score, highest first (stable, so ties keep input order)."""
    return np.argsort(-np.asarray(score, float), kind="stable")


def gains_curve(y_true, score) -> tuple[np.ndarray, np.ndarray]:
    """(fraction of population contacted, fraction of all positives captured), from (0, 0) to (1, 1)."""
    y = np.asarray(y_true, float)[_order(score)]
    n = len(y)
    frac_pop = np.r_[0.0, np.arange(1, n + 1) / n]
    frac_pos = np.r_[0.0, np.cumsum(y) / y.sum()]
    return frac_pop, frac_pos


def lift_table(y_true, score, n_bins: int = 10) -> dict[str, np.ndarray]:
    """Per-bin summary after sorting by score, best bin first.

    rate = share of positives in the bin; lift = rate / overall rate;
    cum_gain = share of all positives found up to and including the bin.
    """
    y = np.asarray(y_true, float)[_order(score)]
    bins = np.array_split(np.arange(len(y)), n_bins)
    n = np.array([len(b) for b in bins])
    pos = np.array([y[b].sum() for b in bins])
    rate = pos / n
    return {"bin": np.arange(1, n_bins + 1), "n": n, "positives": pos, "rate": rate,
            "lift": rate / y.mean(), "cum_gain": np.cumsum(pos) / y.sum()}


def cutoff_for_budget(score, budget: int) -> float:
    """Smallest score threshold that contacts at most `budget` people (ties may contact fewer)."""
    s = np.sort(np.asarray(score, float))[::-1]
    if budget >= len(s):
        return float(s[-1])
    return float(s[budget - 1]) if s[budget - 1] > s[budget] else float(np.nextafter(s[budget - 1], np.inf))


def uplift_by_bin(score, treated, outcome, n_bins: int = 5) -> dict[str, np.ndarray]:
    """Treated-minus-control outcome rate within each score bin (best bin first).

    Needs randomised treatment: the bins are meaningful only if treated and control look alike inside each.
    """
    order = _order(score)
    t = np.asarray(treated, bool)[order]
    y = np.asarray(outcome, float)[order]
    bins = np.array_split(np.arange(len(y)), n_bins)
    uplift = np.array([y[b][t[b]].mean() - y[b][~t[b]].mean() for b in bins])
    return {"bin": np.arange(1, n_bins + 1), "uplift": uplift}
