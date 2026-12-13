"""Chapter 3.1: probability from counting and from simulation.

Exact answers use fractions.Fraction so that no rounding hides a mistake.
Simulated answers use a seeded numpy Generator and report a standard error.
"""
from __future__ import annotations

import itertools
import math
from fractions import Fraction
from typing import Callable, Iterable, Sequence

import numpy as np


def dice_space(n_dice: int, sides: int = 6) -> list[tuple[int, ...]]:
    """All ordered outcomes of rolling `n_dice` fair dice (sides**n_dice tuples)."""
    return list(itertools.product(range(1, sides + 1), repeat=n_dice))


def prob_event(space: Sequence, event: Callable[[object], bool]) -> Fraction:
    """P(event) on a finite space of equally likely outcomes: |A| / |Omega|."""
    if len(space) == 0:
        raise ValueError("sample space is empty")
    hits = sum(1 for w in space if event(w))
    return Fraction(hits, len(space))


def monte_carlo_prob(sample: Callable[[np.random.Generator, int], np.ndarray],
                     event: Callable[[np.ndarray], np.ndarray],
                     n: int, seed: int = 0) -> tuple[float, float]:
    """Estimate P(event) from n simulated outcomes.

    `sample(rng, n)` returns n outcomes (one per row); `event(outcomes)` returns
    a boolean array. Returns (estimate, standard error sqrt(p(1-p)/n)).
    """
    rng = np.random.default_rng(seed)
    hits = np.asarray(event(sample(rng, n)), dtype=bool)
    p = hits.mean()
    return float(p), float(math.sqrt(p * (1 - p) / n))


def n_choose_k(n: int, k: int) -> int:
    """Number of k-element subsets of an n-element set, computed exactly."""
    if k < 0 or k > n:
        return 0
    k = min(k, n - k)
    out = 1
    for i in range(1, k + 1):
        out = out * (n - k + i) // i   # stays an integer at every step
    return out


def n_permutations(n: int, k: int) -> int:
    """Number of ordered arrangements of k items chosen from n: n! / (n-k)!."""
    if k < 0 or k > n:
        return 0
    out = 1
    for i in range(n - k + 1, n + 1):
        out *= i
    return out


def hypergeom_prob(k: int, population: int, successes: int, draws: int) -> Fraction:
    """P(exactly k successes) when drawing `draws` items without replacement
    from `population` items of which `successes` are successes."""
    return Fraction(n_choose_k(successes, k) * n_choose_k(population - successes, draws - k),
                    n_choose_k(population, draws))


def birthday_exact(k: int, days: int = 365) -> Fraction:
    """P(at least two of k people share a birthday), days equally likely."""
    if k > days:
        return Fraction(1)
    p_all_different = Fraction(1)
    for i in range(k):
        p_all_different *= Fraction(days - i, days)
    return 1 - p_all_different


def birthday_simulate(k: int, n_trials: int, days: int = 365, seed: int = 0) -> float:
    """Fraction of n_trials simulated groups of k people with a shared birthday."""
    rng = np.random.default_rng(seed)
    bdays = rng.integers(0, days, size=(n_trials, k))
    bdays.sort(axis=1)
    has_match = (np.diff(bdays, axis=1) == 0).any(axis=1)
    return float(has_match.mean())


def smallest_group_for(p_target: float, days: int = 365) -> int:
    """Smallest k with P(shared birthday among k) >= p_target."""
    k, p_diff = 0, 1.0
    while 1 - p_diff < p_target:
        p_diff *= (days - k) / days
        k += 1
    return k


def union_prob(probs_of_intersections: dict) -> Fraction | float:
    """Inclusion-exclusion: P(A1 or ... or An) from P of every non-empty intersection.

    Keys are frozensets of event labels; the value is P(intersection of those events).
    """
    labels = set().union(*probs_of_intersections)
    total = 0   # int start keeps Fraction inputs exact
    for r in range(1, len(labels) + 1):
        for combo in itertools.combinations(sorted(labels), r):
            total += (-1) ** (r + 1) * probs_of_intersections[frozenset(combo)]
    return total


def at_least_one(p: float, n: int) -> float:
    """P(an event of probability p happens at least once in n independent tries)."""
    return 1 - (1 - p) ** n


def counts_to_probs(counts: Iterable[int]) -> list[float]:
    """Normalise non-negative counts to relative frequencies that sum to 1."""
    counts = list(counts)
    total = sum(counts)
    if total <= 0:
        raise ValueError("counts must have a positive sum")
    return [c / total for c in counts]


def sigma_algebra_from_partition(partition: Sequence[Iterable]) -> set[frozenset]:
    """The smallest event space containing every block of a partition of a finite set Omega:
    all unions of blocks (2**k events for k blocks, including the empty event and Omega)."""
    blocks = [frozenset(b) for b in partition]
    events = set()
    for mask in range(2 ** len(blocks)):
        union: frozenset = frozenset()
        for i, b in enumerate(blocks):
            if mask >> i & 1:
                union |= b
        events.add(union)
    return events


def is_sigma_algebra(events: set[frozenset], omega: Iterable) -> bool:
    """Check the event-space rules on a finite set: contains Omega, closed under complement and union."""
    omega = frozenset(omega)
    if omega not in events:
        return False
    if any(omega - a not in events for a in events):
        return False
    return all(a | b in events for a in events for b in events)


def pushforward(prob: dict, X: Callable[[object], object]) -> dict:
    """Law of a random variable on a finite space: P_X(t) = P(X^-1({t})) for each value t."""
    law: dict = {}
    for w, p in prob.items():
        law[X(w)] = law.get(X(w), 0) + p
    return law
