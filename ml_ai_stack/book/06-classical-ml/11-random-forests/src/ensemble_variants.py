"""Chapter 6.11: voting, and the pasting / random-subspace / random-patch ways of making ensemble members differ."""
from __future__ import annotations

import numpy as np
from scipy.stats import binom
from sklearn.utils.random import sample_without_replacement

MAX_INT = np.iinfo(np.int32).max


# ---------- voting ----------

def hard_vote(fitted, X, classes) -> np.ndarray:
    """Majority of the predicted labels; ties go to the smallest class (as scikit-learn)."""
    votes = np.stack([np.searchsorted(classes, m.predict(X)) for m in fitted])       # (n_models, n_rows)
    counts = np.apply_along_axis(lambda v: np.bincount(v, minlength=len(classes)), 0, votes)
    return classes[np.argmax(counts, axis=0)]


def soft_vote(fitted, X, classes) -> np.ndarray:
    """Class with the highest average predicted probability."""
    proba = np.mean([m.predict_proba(X) for m in fitted], axis=0)
    return classes[np.argmax(proba, axis=1)]


def majority_accuracy(n: int, p: float) -> float:
    """P(more than half of n independent voters, each right with probability p, are right). n odd."""
    return float(binom.sf(n // 2, n, p))


def simulate_majority(n: int, p: float, copy_prob: float, trials: int, seed: int = 0) -> float:
    """Majority-vote accuracy of n voters that are each right with probability p overall.

    With probability `copy_prob` a voter copies one shared coin (right with probability p) instead of
    flipping its own. copy_prob=0 gives independent voters; copy_prob=1 gives identical voters.
    """
    rng = np.random.default_rng(seed)
    shared = rng.random((trials, 1)) < p
    own = rng.random((trials, n)) < p
    copies = rng.random((trials, n)) < copy_prob
    right = np.where(copies, shared, own)
    return float(np.mean(right.sum(axis=1) > n / 2))


# ---------- pasting, subspaces, patches ----------

def bagging_draws(n_estimators: int, n_rows: int, n_features: int, max_samples: int, max_features: int,
                  bootstrap: bool, bootstrap_features: bool, random_state: int):
    """The (feature indices, row indices) of each member, drawn as sklearn.ensemble.BaggingClassifier does.

    A master RandomState draws one seed per member; each member's own RandomState then draws
    its features first and its rows second.
    """
    master = np.random.RandomState(random_state)
    seeds = master.randint(MAX_INT, size=n_estimators)
    out = []
    for seed in seeds:
        rs = np.random.RandomState(seed)
        feats = (rs.randint(0, n_features, max_features) if bootstrap_features
                 else sample_without_replacement(n_features, max_features, random_state=rs))
        rows = (rs.randint(0, n_rows, max_samples) if bootstrap
                else sample_without_replacement(n_rows, max_samples, random_state=rs))
        out.append((feats, rows))
    return out


def mean_pairwise_correlation(errors: np.ndarray) -> float:
    """Average Pearson correlation between members' 0/1 error vectors (rows = members)."""
    C = np.corrcoef(errors)
    n = len(C)
    return float((C.sum() - n) / (n * (n - 1)))
