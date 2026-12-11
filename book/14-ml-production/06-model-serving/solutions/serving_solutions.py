"""Reference solutions for the chapter 14.6 exercises.

Exercise 1. Little's law: L = rate * latency, so 1,200 requests/s at 25 ms keep
1,200 * 0.025 = 30 requests in flight on average. For one worker with service rate
mu = 100/s the M/M/1 mean time in the system is 1 / (mu - lambda): 20 ms at 50/s,
100 ms at 90/s and 1,000 ms at 99/s. Near capacity a small rise in load multiplies
the wait.

Exercise 2. The nearest-rank percentile always returns an observed value; the
interpolated one can return a value nobody saw. On [1, 1, 1, 1, 1, 1, 1, 1, 1, 100]
the median is 1 for both, but p95 is 100 by nearest rank (rank ceil(9.5) = 10) and
55.45 by interpolation, a difference far above 10%.

Exercise 4. Hedging sends a second copy after delay d; the client keeps the first
answer. Choosing d near the unhedged p95 means only about 5% of requests send a second
copy, yet p99 falls sharply because a slow first call is rarely followed by a slow
second one.

Exercise 5. A guard like RangeGuard should usually log and count rather than reject:
the 0.1th and 99.9th percentiles of training data are not hard limits, so a few
legitimate rows fall outside them, and new but valid operating conditions (a new
customer segment) would be refused. A rising count of out-of-range inputs is a drift
signal worth alerting on; rejecting is justified only for values that are impossible
(a negative age).
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from serving import simulate_batching


def concurrency_needed(rate: float, latency_s: float) -> float:
    """Little's law: average requests in flight for an arrival rate and a mean latency."""
    return rate * latency_s


def mm1_time_in_system(arrival_rate: float, service_rate: float) -> float:
    """Mean time in an M/M/1 system, 1 / (mu - lambda); infinity if the queue is unstable."""
    if arrival_rate >= service_rate:
        return math.inf
    return 1.0 / (service_rate - arrival_rate)


def nearest_rank_percentile(values: Sequence[float], p: float) -> float:
    """The ceil(p n / 100)-th smallest value (the smallest for p = 0)."""
    xs = sorted(values)
    if not xs:
        raise ValueError("percentile of an empty list")
    if not 0 <= p <= 100:
        raise ValueError("p must be in [0, 100]")
    rank = max(1, math.ceil(p * len(xs) / 100))
    return xs[rank - 1]


def choose_max_wait(arrivals: Sequence[float], waits: Sequence[float], slo_p99: float,
                    max_batch: int, setup: float, per_item: float) -> float | None:
    """The wait with the fewest model calls among those whose p99 latency meets the target.

    Ties on the number of calls go to the smaller p99. Returns None if none qualifies.
    """
    best, best_key = None, None
    for w in waits:
        lat, sizes = simulate_batching(arrivals, max_batch, w, setup, per_item)
        p99 = float(np.percentile(lat, 99))
        if p99 <= slo_p99:
            key = (len(sizes), p99)
            if best_key is None or key < best_key:
                best, best_key = w, key
    return best


def hedged_latencies(first: Sequence[float], second: Sequence[float], d: float) -> np.ndarray:
    """Latency when a second copy is sent after d seconds: min(first, d + second)."""
    return np.minimum(np.asarray(first, dtype=float), d + np.asarray(second, dtype=float))


def extra_load(first: Sequence[float], d: float) -> float:
    """Fraction of requests whose first copy is still unanswered at d, so they send a second."""
    return float(np.mean(np.asarray(first, dtype=float) > d))


class RangeGuard:
    """Per-feature range check fitted on training data (0.1th to 99.9th percentile)."""

    def __init__(self, low_q: float = 0.1, high_q: float = 99.9):
        self.low_q, self.high_q = low_q, high_q
        self.low_: np.ndarray | None = None
        self.high_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "RangeGuard":
        X = np.asarray(X, dtype=float)
        self.low_ = np.percentile(X, self.low_q, axis=0)
        self.high_ = np.percentile(X, self.high_q, axis=0)
        return self

    def check(self, X: np.ndarray) -> list[list[int]]:
        """For each row, the indices of features outside the fitted range."""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        out = (X < self.low_) | (X > self.high_)
        return [np.flatnonzero(r).tolist() for r in out]


# Exercise 6 -----------------------------------------------------------------

def stabilized_counts(recommendations: list[int], window: int, start: int) -> list[int]:
    """Exercise 6. Replica count applied at each minute under a scale-down stabilisation window.

    Scaling up follows the recommendation at once. Scaling down goes only to the highest
    recommendation among the last `window` + 1 minutes (including this one), and never
    above the current count. Written answer: with window = 0 the count equals the
    recommendation every minute, so a brief lull removes capacity the next burst needs."""
    out, current = [], start
    for i, rec in enumerate(recommendations):
        recent = recommendations[max(0, i - window):i + 1]
        current = rec if rec >= current else min(max(recent), current)
        out.append(current)
    return out


def coverage_under_shift(shift: float, alpha: float = 0.1, repetitions: int = 50) -> float:
    """Exercise 7. Mean coverage of split conformal intervals when the test mileage is multiplied by `shift`.

    The true price curves upward at high mileage and the fitted model is linear. Calibration data
    come from the unshifted world, so the 1 - alpha guarantee holds at shift = 1 and fails as the test
    distribution moves away from the calibration distribution: exchangeability is the assumption.
    """
    import numpy as np
    from sklearn.linear_model import LinearRegression

    from serving_guard import ConformalRegressor

    def data(rng, n, mult=1.0):
        age = rng.uniform(0, 10, n)
        miles = np.clip(15000 * age + rng.normal(0, 8000, n), 0, None) * mult
        return np.c_[age, miles], 30000 - 1800 * age - 0.12 * miles + 1e-7 * miles ** 2 + rng.normal(0, 1500, n)

    covered = []
    for seed in range(repetitions):
        r = np.random.default_rng(seed)
        (Xa, ya), (Xc, yc), (Xt, yt) = data(r, 300), data(r, 200), data(r, 500, shift)
        cr = ConformalRegressor(LinearRegression().fit(Xa, ya).predict).calibrate(Xc, yc, alpha)
        lo, hi = cr.interval(Xt)
        covered.append(np.mean((yt >= lo) & (yt <= hi)))
    return float(np.mean(covered))
