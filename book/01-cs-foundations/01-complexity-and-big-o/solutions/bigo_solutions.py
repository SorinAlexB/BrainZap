"""Reference solutions for the chapter 1.1 exercises.

Exercise 1 (proof). For n >= 1: 5n^2 + 3n + 7 <= 5n^2 + 3n^2 + 7n^2 = 15n^2,
so c = 15, n0 = 1 works. It is not O(n): if 5n^2 + 3n + 7 <= c*n for all large n,
dividing by n gives 5n + 3 + 7/n <= c, which fails once n > c / 5.

Exercise 2 (classify). (a) O(1). (b) O(n). (c) O(n^2): `x in a` is O(n) and it
runs n times. (d) O(n log n): the sort dominates; indexing is O(1).
"""
from __future__ import annotations

import math
from typing import Hashable, Iterable, Sequence


def has_duplicates(items: Iterable[Hashable]) -> bool:
    """O(n) average: one pass, each set lookup and insert is O(1) on average.

    The pair version compares n(n-1)/2 pairs when there are no duplicates,
    and n(n-1)/2 is Theta(n^2).
    """
    seen = set()
    for x in items:
        if x in seen:
            return True
        seen.add(x)
    return False


def two_sum(nums: Sequence[int], target: int) -> tuple[int, int] | None:
    """O(n) average: remember the index of each value already seen."""
    index_of = {}
    for j, x in enumerate(nums):
        i = index_of.get(target - x)
        if i is not None:
            return (i, j)
        index_of.setdefault(x, j)
    return None


def estimate_exponent(sizes: Sequence[float], times: Sequence[float]) -> float:
    """Least-squares slope of log(time) against log(size)."""
    if len(sizes) != len(times) or len(sizes) < 2:
        raise ValueError("need at least two (size, time) pairs")
    if len(set(sizes)) < 2:
        raise ValueError("sizes must not all be equal")
    xs = [math.log(s) for s in sizes]
    ys = [math.log(t) for t in times]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den
