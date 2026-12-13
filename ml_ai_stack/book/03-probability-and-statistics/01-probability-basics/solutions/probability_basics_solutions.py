"""Reference solutions for the chapter 3.1 exercises.

Exercise 1 (written part). Hearts: 13 cards, face cards (J, Q, K): 12, aces: 4.
Intersections: heart and face = 3, heart and ace = 1, face and ace = 0, all three = 0.
Inclusion-exclusion: (13 + 12 + 4 - 3 - 1 - 0 + 0) / 52 = 25/52.

Exercise 6 (proof). P(A and B) = P(A) + P(B) - P(A or B) by inclusion-exclusion,
and P(A or B) <= 1 by the axioms, so P(A and B) >= P(A) + P(B) - 1.
Example: if two tests each pass with probability 0.95, both pass with
probability at least 0.90, whatever the dependence between them.
"""
from __future__ import annotations

import itertools
import math
from fractions import Fraction

import numpy as np

from probability_basics import prob_event, union_prob

RANKS = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"]
SUITS = ["hearts", "diamonds", "clubs", "spades"]


def deck() -> list[tuple[str, str]]:
    """The 52 cards as (rank, suit)."""
    return list(itertools.product(RANKS, SUITS))


def heart_face_or_ace() -> tuple[Fraction, Fraction]:
    """Exercise 1: P(heart or face card or ace) by enumeration and by inclusion-exclusion."""
    d = deck()
    is_heart = lambda c: c[1] == "hearts"
    is_face = lambda c: c[0] in ("J", "Q", "K")
    is_ace = lambda c: c[0] == "A"
    by_count = prob_event(d, lambda c: is_heart(c) or is_face(c) or is_ace(c))
    events = {"H": is_heart, "F": is_face, "A": is_ace}
    inter = {}
    for r in range(1, 4):
        for combo in itertools.combinations("AFH", r):
            inter[frozenset(combo)] = prob_event(d, lambda c, cs=combo: all(events[e](c) for e in cs))
    by_formula = union_prob(inter)
    return by_count, by_formula


def rolls_needed(p_target: float, p: float = 1 / 6) -> int:
    """Exercise 2: smallest n with P(at least one success in n tries) >= p_target.

    1 - (1-p)^n >= t  <=>  n >= log(1-t) / log(1-p).
    """
    return math.ceil(math.log(1 - p_target) / math.log(1 - p) - 1e-12)


def others_needed_to_match_me(p_target: float = 0.5, days: int = 365) -> int:
    """Exercise 3: smallest number of other people so that P(someone shares my birthday) >= p_target."""
    return math.ceil(math.log(1 - p_target) / math.log((days - 1) / days) - 1e-12)


def simulate_match_me(n_others: int, n_trials: int, days: int = 365, seed: int = 0) -> float:
    """Exercise 3: simulated P(at least one of n_others has birthday 0 (mine))."""
    rng = np.random.default_rng(seed)
    b = rng.integers(0, days, size=(n_trials, n_others))
    return float((b == 0).any(axis=1).mean())


def estimate_pi(n: int, seed: int = 0) -> tuple[float, float]:
    """Exercise 4: (estimate of pi, standard error) from n uniform points in the unit square.

    P(point inside quarter circle) = pi/4, so pi_hat = 4 * p_hat and SE = 4 * sqrt(p(1-p)/n).
    """
    rng = np.random.default_rng(seed)
    xy = rng.random((n, 2))
    p = float(((xy ** 2).sum(axis=1) <= 1).mean())
    return 4 * p, 4 * math.sqrt(p * (1 - p) / n)


def points_for_pi_error(se_target: float) -> int:
    """Exercise 4: points needed so the standard error of pi_hat is at most se_target."""
    p = math.pi / 4
    return math.ceil(16 * p * (1 - p) / se_target ** 2)


def prob_triple_birthday(k: int, days: int = 365) -> float:
    """Exercise 5: exact P(at least three of k people share a birthday).

    Add people one at a time. Track (a, b) = number of days with exactly one
    person and with exactly two people; any third person on a 'two' day ends
    the 'no triple' event. The probability of no triple is the total mass left.
    """
    state = {(0, 0): 1.0}
    for _ in range(k):
        nxt: dict[tuple[int, int], float] = {}
        for (a, b), pr in state.items():
            empty = days - a - b
            if empty > 0:   # new person lands on an empty day
                nxt[(a + 1, b)] = nxt.get((a + 1, b), 0.0) + pr * empty / days
            if a > 0:       # lands on a day that had one person
                nxt[(a - 1, b + 1)] = nxt.get((a - 1, b + 1), 0.0) + pr * a / days
            # landing on a 'two' day (prob b/days) creates a triple: drop that mass
        state = nxt
    return 1 - sum(state.values())


def simulate_triple_birthday(k: int, n_trials: int, days: int = 365, seed: int = 0) -> float:
    """Exercise 5: simulated P(some day has at least three of k people)."""
    rng = np.random.default_rng(seed)
    b = rng.integers(0, days, size=(n_trials, k))
    counts = np.zeros((n_trials, days), dtype=np.int64)
    np.add.at(counts, (np.arange(n_trials)[:, None], b), 1)
    return float((counts >= 3).any(axis=1).mean())


def smallest_group_for_triple(p_target: float = 0.5, days: int = 365) -> int:
    """Exercise 5: smallest k with P(triple) >= p_target."""
    k = 3
    while prob_triple_birthday(k, days) < p_target:
        k += 1
    return k
