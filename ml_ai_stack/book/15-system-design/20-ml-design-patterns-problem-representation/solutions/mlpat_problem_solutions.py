"""Solutions to the exercises of chapter 15.20 (tested in tests/test_mlpat_problem.py)."""
from __future__ import annotations

import numpy as np
import torch

from mlpat_labelbias import SoftSharedPair, fit_pair, make_related_tasks
from mlpat_rebalance_more import prior_entropy


def quantile_coverage(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    """Exercise 1: share of targets strictly between the lower and the upper quantile prediction.

    For the true 10% and 90% quantiles of any continuous distribution this is 0.8, because the band
    holds all the probability except the 10% below it and the 10% above it.
    """
    return float(np.mean((y > lo) & (y < hi)))


def bias_init(rate: float) -> float:
    """Exercise 2: output bias log(p / (1 - p)) that makes a fresh network predict the base rate."""
    return float(np.log(rate / (1 - rate)))


def starting_loss(rate: float, bias: float) -> float:
    """Exercise 2: binary cross-entropy of the constant prediction sigmoid(bias) on labels with positive rate `rate`.

    At bias = bias_init(rate) this equals the entropy of the labels. At bias = 0 it is ln 2 for any rate.
    """
    q = 1 / (1 + np.exp(-bias))
    return float(-(rate * np.log(q) + (1 - rate) * np.log(1 - q)))


def hurdle_predictions(p_wet: np.ndarray, amount_if_wet: np.ndarray, rule: str) -> np.ndarray:
    """Exercise 3: combine a rain probability and a conditional amount.

    rule "mean":  p * amount, the expected value (best for squared error).
    rule "route": amount if p > 0.5 else 0 (a hard decision, best for absolute error when the median is 0).
    """
    if rule == "mean":
        return p_wet * amount_if_wet
    if rule == "route":
        return np.where(p_wet > 0.5, amount_if_wet, 0.0)
    raise ValueError(rule)


def weighted_class_ratio(keep: float, n_pos: int, n_neg: int) -> float:
    """Exercise 4: positive-to-negative ratio of the weighted data after keeping a share `keep` of the
    negatives and giving each kept negative the weight 1 / keep. It equals n_pos / n_neg in expectation."""
    return n_pos / ((n_neg * keep) * (1 / keep))


def bma_weights(bics: np.ndarray) -> np.ndarray:
    """Exercise 5: approximate posterior model probabilities exp(-BIC / 2), normalised (equal priors).

    Subtracting the smallest BIC first changes nothing after normalising and avoids underflow.
    """
    b = np.asarray(bics, dtype=float)
    w = np.exp(-(b - b.min()) / 2)
    return w / w.sum()


def max_param_gap(lam: float, seed: int = 0) -> float:
    """Exercise 6: largest absolute difference between corresponding weights of a soft-shared pair after training."""
    x, ya, yb = make_related_tasks(40, seed)
    model = fit_pair(SoftSharedPair(2), x, ya, yb, tie=lam, epochs=300, seed=seed)
    return max(float((pa - pb).abs().max().detach()) for pa, pb in zip(model.a.parameters(), model.b.parameters()))


__all__ = ["quantile_coverage", "bias_init", "starting_loss", "hurdle_predictions", "weighted_class_ratio",
           "bma_weights", "max_param_gap", "prior_entropy", "torch"]
