"""Chapter 6.1: data streams for online learning, and association rules (support, confidence, lift, Apriori)."""
from __future__ import annotations

from itertools import combinations

import numpy as np


def make_stream(n_chunks: int = 20, chunk: int = 200, coef=(3.0, -2.0), flip_at: int | None = None,
                noise: float = 0.5, seed: int = 0):
    """Yield (X, y) chunks of a linear stream y = X @ coef + 1 + noise.

    If flip_at is given, the coefficients change sign from that chunk on (concept drift).
    """
    rng = np.random.default_rng(seed)
    w = np.asarray(coef, dtype=float)
    for t in range(n_chunks):
        X = rng.normal(size=(chunk, len(w)))
        wt = -w if flip_at is not None and t >= flip_at else w
        yield X, X @ wt + 1.0 + rng.normal(0, noise, chunk)


def support(baskets: list[frozenset], itemset: frozenset) -> float:
    """Fraction of baskets that contain every item of the itemset."""
    return sum(itemset <= b for b in baskets) / len(baskets)


def rule_metrics(baskets: list[frozenset], lhs: frozenset, rhs: frozenset) -> dict[str, float]:
    """Support, confidence and lift of the rule lhs -> rhs.

    confidence = support(lhs | rhs) / support(lhs); lift = confidence / support(rhs).
    """
    s_both = support(baskets, lhs | rhs)
    conf = s_both / support(baskets, lhs)
    return {"support": s_both, "confidence": conf, "lift": conf / support(baskets, rhs)}


def apriori(baskets: list[frozenset], min_support: float) -> tuple[dict[frozenset, float], int]:
    """Frequent itemsets by level-wise search. Returns (itemset -> support, number of candidates counted).

    A k-item candidate is only counted if every (k-1)-item subset was frequent (the Apriori pruning rule:
    supersets of an infrequent set cannot be frequent).
    """
    items = sorted({i for b in baskets for i in b})
    frequent: dict[frozenset, float] = {}
    counted = 0
    level = [frozenset([i]) for i in items]
    while level:
        survivors = []
        for cand in level:
            counted += 1
            s = support(baskets, cand)
            if s >= min_support:
                frequent[cand] = s
                survivors.append(cand)
        k = len(level[0]) + 1
        keep = set(survivors)
        nxt = {a | b for a, b in combinations(survivors, 2) if len(a | b) == k}
        level = [c for c in nxt if all(frozenset(sub) in keep for sub in combinations(c, k - 1))]
        level.sort(key=lambda s: sorted(s))
    return frequent, counted
