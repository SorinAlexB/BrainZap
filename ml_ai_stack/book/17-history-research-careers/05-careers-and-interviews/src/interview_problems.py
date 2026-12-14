"""Worked solutions to classic ML-interview problems, each with its reasoning in
the docstring: top-k frequent items, reservoir sampling, A/B-test sample size,
expected coin tosses to a pattern, and a SQL window-function query."""
from __future__ import annotations

import heapq
import math
from collections import Counter
from collections.abc import Hashable, Iterable
from statistics import NormalDist

import numpy as np


def top_k_frequent(items: Iterable[Hashable], k: int) -> list:
    """The k most frequent items, most frequent first; ties go to the item seen first.

    Count in O(n), then keep a size-k selection over the u distinct items with
    `heapq.nsmallest`, O(u log k) time and O(u) space. Sorting all u counts would be
    O(u log u); a heap wins when k is much smaller than u."""
    counts: Counter = Counter()
    first_seen: dict = {}
    for i, x in enumerate(items):
        counts[x] += 1
        first_seen.setdefault(x, i)
    best = heapq.nsmallest(k, counts, key=lambda x: (-counts[x], first_seen[x]))
    return best


def reservoir_sample(stream: Iterable, k: int, rng: np.random.Generator) -> list:
    """Uniform sample of k items from a stream of unknown length in one pass and O(k)
    memory (Algorithm R, described by Vitter, 1985).

    Keep the first k items. For the i-th item (0-based, i >= k) draw j uniformly from
    0..i; if j < k, replace slot j. Induction: after i + 1 items every item seen so
    far is in the reservoir with probability k / (i + 1). The new item enters with
    probability k / (i + 1); an old item survives with probability
    (k / i) * (1 - 1 / (i + 1)) = k / (i + 1)."""
    reservoir: list = []
    for i, x in enumerate(stream):
        if i < k:
            reservoir.append(x)
        else:
            j = int(rng.integers(0, i + 1))
            if j < k:
                reservoir[j] = x
    return reservoir


def ab_sample_size(p_base: float, mde_abs: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Users needed per group to detect an absolute lift of `mde_abs` over a baseline
    conversion rate `p_base` with a two-sided two-proportion z-test.

    With p1 = p_base, p2 = p1 + mde_abs and pbar = (p1 + p2) / 2,
    n = ( z_{1-alpha/2} sqrt(2 pbar (1 - pbar)) + z_{power} sqrt(p1 (1-p1) + p2 (1-p2)) )^2 / (p2 - p1)^2.
    The first term uses the variance under the null (equal rates), the second under
    the alternative. Halving the detectable lift quadruples n."""
    p1, p2 = p_base, p_base + mde_abs
    if not (0 < p1 < 1 and 0 < p2 < 1) or mde_abs == 0:
        raise ValueError("rates must be in (0, 1) and the lift must be non-zero")
    nd = NormalDist()
    za, zb = nd.inv_cdf(1 - alpha / 2), nd.inv_cdf(power)
    pbar = (p1 + p2) / 2
    n = (za * math.sqrt(2 * pbar * (1 - pbar)) + zb * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2 / (p2 - p1) ** 2
    return math.ceil(n)


def expected_tosses(pattern: str) -> float:
    """Expected number of fair-coin tosses until `pattern` (a string over 'H', 'T')
    first appears.

    State = length of the longest suffix of the tosses so far that is a prefix of the
    pattern. E[L] = 0 and E[s] = 1 + (E[next(s,H)] + E[next(s,T)]) / 2 for s < L: a
    linear system. For 'HH' the answer is 6 and for 'HT' it is 4, although both are
    equally likely at any position: HH can overlap itself, so a failed attempt
    wastes more."""
    L = len(pattern)

    def nxt(s: int, c: str) -> int:
        t = pattern[:s] + c
        while t and not pattern.startswith(t):
            t = t[1:]
        return len(t)

    A = np.eye(L)
    b = np.ones(L)
    for s in range(L):
        for c in "HT":
            n = nxt(s, c)
            if n < L:
                A[s, n] -= 0.5
    return float(np.linalg.solve(A, b)[0])


SECOND_HIGHEST_SQL = """
SELECT department, name, salary
FROM (
    SELECT department, name, salary,
           DENSE_RANK() OVER (PARTITION BY department ORDER BY salary DESC) AS r
    FROM employees
) AS ranked
WHERE r = 2
ORDER BY department, name
"""
# DENSE_RANK gives tied salaries the same rank and does not skip ranks, so "second
# highest salary" means the second distinct value. RANK would skip rank 2 after a tie
# for first place; ROW_NUMBER would break ties arbitrarily.
