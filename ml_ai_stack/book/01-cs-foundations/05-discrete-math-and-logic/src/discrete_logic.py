"""Sets, counting and propositional logic from scratch, for chapter 1.5."""
from __future__ import annotations

import inspect
from itertools import product
from typing import Any, Callable, Iterable


# ----- sets ------------------------------------------------------------------

def power_set(items: Iterable[Any]) -> list[frozenset]:
    """All 2^n subsets. Subset number b contains item i exactly when bit i of b is 1."""
    xs = list(items)
    return [frozenset(x for i, x in enumerate(xs) if b >> i & 1) for b in range(2 ** len(xs))]


def cartesian(a: Iterable[Any], b: Iterable[Any]) -> list[tuple[Any, Any]]:
    """A x B: every ordered pair (x, y) with x in A and y in B."""
    return [(x, y) for x in a for y in b]


def jaccard(a: set, b: set) -> float:
    """|A intersect B| / |A union B|; defined as 1.0 for two empty sets."""
    union = len(a | b)
    return 1.0 if union == 0 else len(a & b) / union


# ----- counting --------------------------------------------------------------

def factorial(n: int) -> int:
    """n! = 1 * 2 * ... * n, with 0! = 1."""
    if n < 0:
        raise ValueError("n must be >= 0")
    out = 1
    for k in range(2, n + 1):
        out *= k
    return out


def permutations_count(n: int, k: int) -> int:
    """Ordered selections of k distinct items from n: n! / (n-k)!."""
    if not 0 <= k <= n:
        return 0
    out = 1
    for i in range(n - k + 1, n + 1):
        out *= i
    return out


def combinations_count(n: int, k: int) -> int:
    """Unordered selections of k items from n: n! / (k! (n-k)!).

    Multiplying and dividing one factor at a time keeps every intermediate
    value an exact integer: after step i the value is C(n-k+i, i).
    """
    if not 0 <= k <= n:
        return 0
    k = min(k, n - k)
    out = 1
    for i in range(1, k + 1):
        out = out * (n - k + i) // i
    return out


def birthday_collision(k: int, m: int) -> float:
    """Probability that k items hashed uniformly into m buckets include a collision."""
    if k > m:
        return 1.0
    p_distinct = 1.0
    for i in range(k):
        p_distinct *= (m - i) / m
    return 1.0 - p_distinct


# ----- logic -----------------------------------------------------------------

def implies(p: bool, q: bool) -> bool:
    """Material implication p -> q: false only when p is true and q is false."""
    return (not p) or q


def truth_table(f: Callable[..., bool]) -> list[tuple[tuple[bool, ...], bool]]:
    """Evaluate f on every combination of truth values of its arguments."""
    n = len(inspect.signature(f).parameters)
    return [(vals, bool(f(*vals))) for vals in product([False, True], repeat=n)]


def is_tautology(f: Callable[..., bool]) -> bool:
    """True if f is true for every assignment of its arguments."""
    return all(out for _, out in truth_table(f))


def equivalent(f: Callable[..., bool], g: Callable[..., bool]) -> bool:
    """True if f and g (same number of arguments) agree on every assignment."""
    tf, tg = truth_table(f), truth_table(g)
    return len(tf) == len(tg) and all(a == b for (_, a), (_, b) in zip(tf, tg))


def format_truth_table(f: Callable[..., bool]) -> str:
    """The truth table as aligned text with T and F."""
    names = list(inspect.signature(f).parameters)
    lines = [" ".join(names) + " | out"]
    for vals, out in truth_table(f):
        lines.append(" ".join("T" if v else "F" for v in vals) + " | " + ("T" if out else "F"))
    return "\n".join(lines)
