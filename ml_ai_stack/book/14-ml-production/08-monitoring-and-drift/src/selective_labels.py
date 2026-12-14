"""Labels that exist only where the model looked (chapter 14.8, step 10).

make_transactions       synthetic card transactions; fraud pattern B (a region) is invisible to the old model
audit_sample            labelled rows = every flagged row plus a uniform random share of the others
ht_recall_precision     Horvitz-Thompson (inverse-probability weighted) recall and precision
naive_recall_precision  the same quantities computed as if the labelled rows were everything
make_applicants         synthetic credit applicants whose default risk is nonlinear in two features
approve                 approval by score cut-off, with an optional random exploration share below the cut-off
"""
from __future__ import annotations

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def make_transactions(n: int, rng: np.random.Generator, pattern_b: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Features (amount z-score, velocity z-score, new-device flag) and a fraud label.

    Pattern A: fraud probability rises with amount and velocity together. Pattern B (only if pattern_b): fraud
    with probability 0.5 on new devices when both amount and velocity are low, a region that a model trained
    before pattern B appeared scores as safe.
    """
    a, v = rng.normal(size=n), rng.normal(size=n)
    d = (rng.random(n) < 0.3).astype(float)
    fraud_a = rng.random(n) < _sigmoid(-6 + 2 * a + 2 * v)
    in_b = (d == 1) & (a < -0.3) & (v < -0.3)
    fraud_b = pattern_b & in_b & (rng.random(n) < 0.5)
    return np.c_[a, v, d], (fraud_a | fraud_b).astype(int)


def audit_sample(flagged: np.ndarray, audit_rate: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Return (labelled mask, inclusion probability of each row).

    Flagged rows are always investigated (probability 1). Each unflagged row is drawn into the audit with
    probability `audit_rate`, independently, so its inclusion probability is known exactly.
    """
    audited = (~flagged) & (rng.random(len(flagged)) < audit_rate)
    return flagged | audited, np.where(flagged, 1.0, audit_rate)


def ht_recall_precision(y: np.ndarray, flagged: np.ndarray, labelled: np.ndarray, pi: np.ndarray) -> tuple[float, float]:
    """Recall and precision of the flag, estimated from labelled rows weighted by 1 / inclusion probability.

    Horvitz-Thompson: the weighted sum of a quantity over the labelled rows is unbiased for its sum over all rows.
    """
    w = 1.0 / pi[labelled]
    yl, fl = y[labelled], flagged[labelled]
    caught = float((w * yl * fl).sum())
    return caught / float((w * yl).sum()), caught / float((w * fl).sum())


def naive_recall_precision(y: np.ndarray, flagged: np.ndarray, labelled: np.ndarray) -> tuple[float, float]:
    """Recall and precision computed on the labelled rows alone, every row counted once."""
    yl, fl = y[labelled], flagged[labelled]
    tp = float((yl * fl).sum())
    return tp / float(yl.sum()), tp / float(fl.sum())


def make_applicants(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Features (income z, debt-ratio z), default outcome (0/1) and the true default probability.

    Risk falls with income and rises with debt, convexly: the debt term is quadratic.
    """
    X = rng.normal(size=(n, 2))
    p = _sigmoid(-1.5 - 1.0 * X[:, 0] + 0.8 * X[:, 1] + 0.9 * X[:, 1] ** 2)
    return X, (rng.random(n) < p).astype(int), p


def old_score(X: np.ndarray) -> np.ndarray:
    """The existing scorecard: linear in the two features, higher means riskier."""
    return -1.0 * X[:, 0] + 0.8 * X[:, 1]


def approve(X: np.ndarray, approve_share: float, explore: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Approve the lowest-risk `approve_share` of applicants by the old score; also approve each other applicant
    at random with probability `explore`. Returns (approved mask, approval probability of each applicant)."""
    s = old_score(X)
    cut = np.quantile(s, approve_share)
    below = s < cut
    approved = below | ((~below) & (rng.random(len(s)) < explore))
    return approved, np.where(below, 1.0, explore)
