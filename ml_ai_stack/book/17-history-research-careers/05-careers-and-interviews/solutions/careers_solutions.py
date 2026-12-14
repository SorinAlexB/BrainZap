"""Reference solutions for the chapter 17.5 exercises.

Exercise 1 (answer). For someone who has finished Parts 1 to 3 and Part 5, the
data analyst role is fully covered (core parts 01, 03, 05) and ranks first.

Exercise 2 (written). Typical problems in a weak portfolio README: it opens with
the tool list ("Python, PyTorch, Docker") instead of the problem and the result;
it reports one accuracy with no baseline, no seeds and no error analysis; the
data source and licence are missing; the project is a copy of a well-known
tutorial (Titanic, MNIST, a stock-price LSTM) with no new question; there is no
way to rerun it; limitations are absent. Fixes: lead with the question and the
number that answers it, add a baseline and an interval, show three real failures,
state the data licence, give one command that reproduces the table, and say what
the project cannot show.

Exercise 4 (answer). ab_power(3841, 0.10, 0.12) is 0.800; with a quarter of the
sample (960 per group) power falls to about 0.29, so the test would miss a real
2-point lift more than two times in three.

Exercise 6 (written): an outline for 'design a system that flags fraudulent
listings on a marketplace'. (1) Clarify: what is a fraud, who acts on a flag
(human reviewers with a fixed daily capacity?), what is the cost of a false
positive (a blocked honest seller) against a miss. (2) Metric: precision at the
reviewers' capacity and recall of confirmed fraud, plus the share of honest
sellers blocked; not accuracy, since fraud is rare. (3) Data and labels: reviewer
decisions and chargebacks; labels arrive late and only for listings that were
reviewed, so the training set is biased by the old system (selection bias). (4)
Baseline: hand-written rules; then gradient-boosted trees on listing, seller and
behaviour features; text and image models later. (5) Serving: score at listing
time under a latency budget, with a cheap model first and a heavier one for
borderline cases. (6) Evaluation: time-based split, not random; shadow mode
before launch. (7) Monitoring: drift in features and score distribution,
reviewer agreement, adversarial adaptation by fraudsters. (8) Feedback loops:
blocked listings never produce labels, so keep a small random review sample.
See chapter 15.14 for the general method.
"""
from __future__ import annotations

import heapq
import math
from statistics import NormalDist

import numpy as np

from careers_map import ROLES


def rank_roles(completed_parts: set[str]) -> list[tuple[str, float]]:
    """Roles sorted by the fraction of their core parts you have completed
    (highest first; ties by name)."""
    scored = [(name, sum(p in completed_parts for p in r.core) / len(r.core)) for name, r in ROLES.items()]
    return sorted(scored, key=lambda t: (-t[1], t[0]))


class MedianStream:
    """Running median of a stream with two heaps: a max-heap for the lower half and a
    min-heap for the upper half, sizes differing by at most one. O(log n) per insert,
    O(1) per query."""

    def __init__(self) -> None:
        self._low: list[float] = []     # max-heap stored negated
        self._high: list[float] = []

    def add(self, x: float) -> None:
        if not self._low or x <= -self._low[0]:
            heapq.heappush(self._low, -x)
        else:
            heapq.heappush(self._high, x)
        if len(self._low) > len(self._high) + 1:
            heapq.heappush(self._high, -heapq.heappop(self._low))
        elif len(self._high) > len(self._low):
            heapq.heappush(self._low, -heapq.heappop(self._high))

    def median(self) -> float:
        if not self._low:
            raise ValueError("empty stream")
        if len(self._low) > len(self._high):
            return float(-self._low[0])
        return (-self._low[0] + self._high[0]) / 2


def ab_power(n_per_group: int, p1: float, p2: float, alpha: float = 0.05) -> float:
    """Power of the two-sided two-proportion z-test with n per group (normal
    approximation, null variance in the critical value, alternative variance in the
    standard error). The inverse of `ab_sample_size`."""
    nd = NormalDist()
    za = nd.inv_cdf(1 - alpha / 2)
    pbar = (p1 + p2) / 2
    se0 = math.sqrt(2 * pbar * (1 - pbar) / n_per_group)
    se1 = math.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / n_per_group)
    return nd.cdf((abs(p2 - p1) - za * se0) / se1)


def weighted_reservoir(stream, weights, k: int, rng: np.random.Generator) -> list:
    """Weighted sampling without replacement from a stream (Efraimidis and Spirakis's
    A-Res). Give each item the key u^(1/w) with u uniform on (0, 1) and keep the k
    largest keys; computed as log(u) / w to avoid underflow. With k = 1 the item i is
    chosen with probability w_i / sum(w)."""
    heap: list[tuple[float, int, object]] = []
    for i, (x, w) in enumerate(zip(stream, weights)):
        if w <= 0:
            raise ValueError("weights must be positive")
        key = math.log(rng.random()) / w
        if len(heap) < k:
            heapq.heappush(heap, (key, i, x))
        elif key > heap[0][0]:
            heapq.heapreplace(heap, (key, i, x))
    return [x for _, _, x in sorted(heap, reverse=True)]
