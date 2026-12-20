"""Reference solutions for the chapter 14.17 exercises."""
from __future__ import annotations

import random

import numpy as np

from training_data import ABSTAIN, precision_recall_at


def weighted_reservoir(stream, k: int, seed: int = 0) -> list:
    """Efraimidis-Spirakis A-Res: sample k items with probability proportional to weight from a stream of
    (item, weight) pairs, keeping the k largest keys u^(1/w)."""
    import heapq
    rng = random.Random(seed)
    heap = []
    for item, w in stream:
        key = rng.random() ** (1.0 / w)
        if len(heap) < k:
            heapq.heappush(heap, (key, item))
        elif key > heap[0][0]:
            heapq.heapreplace(heap, (key, item))
    return [item for _, item in heap]


def lf_overlap(L: np.ndarray) -> np.ndarray:
    """Pairwise overlap: share of examples where both LFs vote, a first check for correlated LFs."""
    v = L != ABSTAIN
    return (v[:, :, None] & v[:, None, :]).mean(0)


def entropy_sampling(proba: np.ndarray, batch: int) -> np.ndarray:
    """Indices of the `batch` examples with the highest predictive entropy."""
    h = -(proba * np.log(np.clip(proba, 1e-12, 1))).sum(1)
    return np.argsort(-h)[:batch]


def random_oversample(X, y, seed: int = 0):
    """Duplicate minority-class rows at random until the classes are balanced."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    minority, majority = (pos, neg) if len(pos) < len(neg) else (neg, pos)
    extra = rng.choice(minority, size=len(majority) - len(minority), replace=True)
    idx = np.r_[np.arange(len(y)), extra]
    return X[idx], y[idx]


def expected_cost_threshold(c_fp: float, c_fn: float) -> float:
    """With calibrated probabilities, flag when p * c_fn > (1 - p) * c_fp, i.e. p > c_fp / (c_fp + c_fn)."""
    return c_fp / (c_fp + c_fn)


def best_threshold_by_cost(y, score, c_fp: float, c_fn: float) -> float:
    """The threshold minimising total cost on (validation) data."""
    best, best_t = None, 0.5
    for t in np.unique(score):
        pred = score >= t
        cost = c_fp * int((pred & (y == 0)).sum()) + c_fn * int((~pred & (y == 1)).sum())
        if best is None or cost < best:
            best, best_t = cost, float(t)
    return best_t
