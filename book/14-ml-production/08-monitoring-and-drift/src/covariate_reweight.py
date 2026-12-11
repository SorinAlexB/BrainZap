"""After drift is found: importance weights (chapter 14.8, step 11).

group_weights            w = new share / training share for each group
density_ratio_weights    w(x) = p_new(x) / p_ref(x), estimated with a classifier that separates reference from new rows
effective_sample_size    (sum w)^2 / sum w^2: how many equally weighted rows the weighted sample is worth
weighted_mse             mean squared error with optional weights
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression


def group_weights(train_shares: dict[str, float], new_shares: dict[str, float]) -> dict[str, float]:
    """Importance weight of each group: its share in the new population over its share in the training sample."""
    if set(train_shares) != set(new_shares):
        raise ValueError("both share tables need the same groups")
    for name, shares in (("train", train_shares), ("new", new_shares)):
        if abs(sum(shares.values()) - 1.0) > 1e-9:
            raise ValueError(f"{name} shares must sum to 1")
    return {g: new_shares[g] / train_shares[g] for g in train_shares}


def density_ratio_weights(X_ref: np.ndarray, X_new: np.ndarray, C: float = 1.0) -> np.ndarray:
    """Weights for the reference rows, w_i = p_new(x_i) / p_ref(x_i).

    A classifier c(x) = P(row is new | x) is fitted on the pooled rows; by Bayes' rule
    p_new(x) / p_ref(x) = (c / (1 - c)) * (n_ref / n_new). A linear (logistic) classifier is exact when the two
    densities are Gaussians with equal covariance; use a richer classifier otherwise.
    """
    X = np.vstack([X_ref, X_new])
    z = np.r_[np.zeros(len(X_ref)), np.ones(len(X_new))]
    c = LogisticRegression(C=C, max_iter=1000).fit(X, z).predict_proba(X_ref)[:, 1]
    return c / (1.0 - c) * (len(X_ref) / len(X_new))


def effective_sample_size(w: np.ndarray) -> float:
    w = np.asarray(w, dtype=float)
    return float(w.sum() ** 2 / (w ** 2).sum())


def weighted_mse(y: np.ndarray, pred: np.ndarray, w: np.ndarray | None = None) -> float:
    err = (np.asarray(y) - np.asarray(pred)) ** 2
    return float(np.average(err, weights=w))
