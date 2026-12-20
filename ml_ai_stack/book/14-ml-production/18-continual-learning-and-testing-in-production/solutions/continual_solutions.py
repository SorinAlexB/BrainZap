"""Reference solutions for the chapter 14.18 exercises."""
from __future__ import annotations

import math

import numpy as np

from continual import two_proportion_z


def best_interval(staleness, value_per_point: float, cost_per_retrain: float, horizon_days: int = 30):
    """Pick the retraining interval T (days) maximising value minus cost over a horizon, using a staleness
    curve [(lag, accuracy)]: with interval T the model's average lag is about (T + 1) / 2 days."""
    lags = np.array([l for l, _ in staleness], float)
    accs = np.array([a for _, a in staleness], float)
    best = None
    for T in range(1, horizon_days + 1):
        acc = float(np.interp((T + 1) / 2, lags, accs))
        net = 100 * acc * value_per_point * horizon_days - cost_per_retrain * math.ceil(horizon_days / T)
        if best is None or net > best[1]:
            best = (T, net)
    return best[0]


def peeking_false_positive_rate(n_per_arm: int, looks: int, p: float = 0.05, sims: int = 400, seed: int = 0) -> float:
    """Simulate A/A tests (no real difference) checked `looks` times at equal intervals, stopping at the
    first p < 0.05. Returns the share of tests that declare a difference."""
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(sims):
        a = rng.random(n_per_arm) < p
        b = rng.random(n_per_arm) < p
        for k in range(1, looks + 1):
            m = n_per_arm * k // looks
            if a[:m].sum() + b[:m].sum() == 0:
                continue
            if two_proportion_z(int(a[:m].sum()), m, int(b[:m].sum()), m)[1] < 0.05:
                hits += 1
                break
    return hits / sims


def balanced_interleave_credit(a, b, clicks) -> int:
    """Balanced interleaving's credit rule: find the lowest click rank in each ranker's list (k = the
    smaller of the deepest clicked rank in A and in B) and compare how many clicked documents each ranker has
    in its top k. Returns +1 if B wins, -1 if A wins, 0 for a tie."""
    if not clicks:
        return 0
    ra = {int(d): i for i, d in enumerate(a)}
    rb = {int(d): i for i, d in enumerate(b)}
    k = min(max(ra[c] for c in clicks), max(rb[c] for c in clicks)) + 1
    ca = sum(ra[c] < k for c in clicks)
    cb = sum(rb[c] < k for c in clicks)
    return int(np.sign(cb - ca))


def epsilon_greedy(rates, n: int, eps: float = 0.1, seed: int = 0):
    """Epsilon-greedy routing for comparison with Thompson sampling: returns total successes."""
    rng = np.random.default_rng(seed)
    k = len(rates)
    s, c = np.zeros(k), np.zeros(k)
    total = 0
    for i in range(n):
        arm = int(rng.integers(k)) if rng.random() < eps or i < k else int(np.argmax(s / np.maximum(c, 1)))
        r = rng.random() < rates[arm]
        s[arm] += r
        c[arm] += 1
        total += r
    return int(total)
