"""Group fairness metrics, the Chouldechova identity, and two mitigations, from scratch.

Conventions: y (true label) and y_hat (decision) are 0/1 arrays, a is the group
(0/1 or any small set of values), scores are predicted probabilities in [0, 1].
"""
from __future__ import annotations

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Logistic function."""
    return 1.0 / (1.0 + np.exp(-z))


def make_lending_data(n: int = 20000, seed: int = 0) -> dict[str, np.ndarray]:
    """Synthetic loan data with a protected group a, two noisy skill features and a proxy.

    A latent creditworthiness u has mean +0.3 in group 0 and -0.3 in group 1 (a stand-in for
    historical differences in opportunity). Repayment y depends only on u. Features x1, x2 are
    noisy measurements of u; x3 ("postcode") carries information about a but none about y beyond a.
    """
    rng = np.random.default_rng(seed)
    a = (rng.random(n) < 0.4).astype(int)
    u = rng.normal(np.where(a == 1, -0.3, 0.3), 1.0)
    y = (rng.random(n) < sigmoid(2.0 * u)).astype(int)
    x1 = u + rng.normal(0, 0.8, n)
    x2 = u + rng.normal(0, 0.8, n)
    x3 = a + rng.normal(0, 0.3, n)
    return {"X": np.column_stack([x1, x2, x3]), "y": y, "a": a}


def confusion(y: np.ndarray, y_hat: np.ndarray) -> dict[str, int]:
    """Counts tp, fp, tn, fn."""
    y, y_hat = np.asarray(y).astype(bool), np.asarray(y_hat).astype(bool)
    return {"tp": int(np.sum(y & y_hat)), "fp": int(np.sum(~y & y_hat)),
            "tn": int(np.sum(~y & ~y_hat)), "fn": int(np.sum(y & ~y_hat))}


def rates(y: np.ndarray, y_hat: np.ndarray) -> dict[str, float]:
    """Base rate, selection rate, TPR, FPR, PPV and accuracy of one group (nan where undefined)."""
    c = confusion(y, y_hat)
    n = sum(c.values())
    div = lambda a, b: a / b if b else float("nan")  # noqa: E731
    return {"base_rate": div(c["tp"] + c["fn"], n),
            "selection_rate": div(c["tp"] + c["fp"], n),
            "tpr": div(c["tp"], c["tp"] + c["fn"]),
            "fpr": div(c["fp"], c["fp"] + c["tn"]),
            "ppv": div(c["tp"], c["tp"] + c["fp"]),
            "accuracy": div(c["tp"] + c["tn"], n)}


def group_rates(y: np.ndarray, y_hat: np.ndarray, a: np.ndarray) -> dict:
    """rates() for each value of the group attribute a."""
    return {g: rates(y[a == g], y_hat[a == g]) for g in np.unique(a)}


def demographic_parity_difference(y_hat: np.ndarray, a: np.ndarray) -> float:
    """max - min over groups of P(y_hat = 1 | a = g)."""
    sel = [np.mean(y_hat[a == g]) for g in np.unique(a)]
    return float(max(sel) - min(sel))


def disparate_impact_ratio(y_hat: np.ndarray, a: np.ndarray) -> float:
    """min / max over groups of the selection rate (the 'four-fifths rule' compares this with 0.8)."""
    sel = [np.mean(y_hat[a == g]) for g in np.unique(a)]
    return float(min(sel) / max(sel))


def equalized_odds_difference(y: np.ndarray, y_hat: np.ndarray, a: np.ndarray) -> float:
    """Larger of the TPR gap and the FPR gap between groups."""
    r = group_rates(y, y_hat, a).values()
    tpr = [v["tpr"] for v in r]
    fpr = [v["fpr"] for v in r]
    return float(max(max(tpr) - min(tpr), max(fpr) - min(fpr)))


def calibration_by_group(y: np.ndarray, scores: np.ndarray, a: np.ndarray, bins: int = 5) -> dict:
    """For each group: (mean score, fraction positive, count) in each of `bins` equal-width score bins."""
    edges = np.linspace(0, 1, bins + 1)
    out = {}
    for g in np.unique(a):
        s, t = scores[a == g], y[a == g]
        idx = np.clip(np.digitize(s, edges[1:-1]), 0, bins - 1)
        out[g] = [(float(s[idx == k].mean()), float(t[idx == k].mean()), int(np.sum(idx == k)))
                  for k in range(bins) if np.any(idx == k)]
    return out


def chouldechova_fpr(base_rate: float, ppv: float, tpr: float) -> float:
    """FPR implied by base rate p, PPV and TPR: p / (1 - p) * (1 - PPV) / PPV * TPR."""
    return base_rate / (1 - base_rate) * (1 - ppv) / ppv * tpr


def threshold_for_rate(values: np.ndarray, rate: float) -> float:
    """Threshold t such that the fraction of values >= t is as close to `rate` as the data allow."""
    v = np.sort(values)[::-1]
    k = int(round(rate * len(v)))
    if k <= 0:
        return float(v[0]) + 1e-12
    return float(v[min(k, len(v)) - 1])


def equal_opportunity_thresholds(y: np.ndarray, scores: np.ndarray, a: np.ndarray, target_tpr: float) -> dict:
    """Per-group thresholds that give every group (approximately) the same TPR (Hardt et al. 2016)."""
    return {g: threshold_for_rate(scores[(a == g) & (y == 1)], target_tpr) for g in np.unique(a)}


def apply_thresholds(scores: np.ndarray, a: np.ndarray, thresholds: dict) -> np.ndarray:
    """Decision 1 where the score reaches its group's threshold."""
    t = np.array([thresholds[g] for g in a])
    return (scores >= t).astype(int)


def reweighing_weights(y: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Kamiran-Calders weights P(a) P(y) / P(a, y): make y and a independent in the weighted data."""
    w = np.empty(len(y))
    for g in np.unique(a):
        for c in np.unique(y):
            m = (a == g) & (y == c)
            w[m] = np.mean(a == g) * np.mean(y == c) / np.mean(m)
    return w
