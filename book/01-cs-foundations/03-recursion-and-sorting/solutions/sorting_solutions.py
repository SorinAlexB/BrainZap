"""Reference solutions for the chapter 1.3 exercises.

Exercise 2 (written), with T(n) = a T(n/b) + Theta(n^d):
(a) a=4, b=2, d=1: log2 4 = 2 > 1, leaves dominate: Theta(n^2).
(b) a=1, b=2, d=1: log2 1 = 0 < 1, top level dominates: Theta(n).
(c) a=3, b=2, d=1: log2 3 ~ 1.585 > 1: Theta(n^log2(3)) ~ Theta(n^1.585).
(d) a=2, b=2, d=2: log2 2 = 1 < 2: Theta(n^2).

Exercise 4 (written). With a random pivot, the part we recurse into has expected
size at most 3n/4 (the pivot lands in the middle half with probability 1/2,
and then the larger part has at most 3n/4 items). The expected work is then at
most a geometric series n + (3/4)n + (3/4)^2 n + ... = 4n = O(n). Quicksort is
n log n because it recurses into *both* parts; quickselect follows only one.
"""
from __future__ import annotations

import random
from typing import Any, Sequence


def nested_sum(x: Any) -> float:
    """Sum every number in a nested list, recursively."""
    if isinstance(x, list):
        return sum(nested_sum(item) for item in x)
    return x


def nested_sum_iter(x: Any) -> float:
    """Same as nested_sum with an explicit stack: no recursion depth limit."""
    total, stack = 0, [x]
    while stack:
        item = stack.pop()
        if isinstance(item, list):
            stack.extend(item)
        else:
            total += item
    return total


def _sort_count(a: list[Any]) -> tuple[list[Any], int]:
    if len(a) <= 1:
        return a, 0
    mid = len(a) // 2
    left, inv_l = _sort_count(a[:mid])
    right, inv_r = _sort_count(a[mid:])
    out, i, j, inv = [], 0, 0, inv_l + inv_r
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            out.append(left[i])
            i += 1
        else:
            out.append(right[j])
            inv += len(left) - i       # right[j] is smaller than every remaining left item
            j += 1
    out.extend(left[i:])
    out.extend(right[j:])
    return out, inv


def count_inversions(a: Sequence[Any]) -> int:
    """Number of pairs i < j with a[i] > a[j], in O(n log n)."""
    return _sort_count(list(a))[1]


def quickselect(a: Sequence[Any], k: int, rng: random.Random | None = None) -> Any:
    """k-th smallest item (0-based) in expected O(n)."""
    if not 0 <= k < len(a):
        raise IndexError("k out of range")
    rng = rng or random.Random(0)
    items = list(a)
    while True:
        pivot = items[rng.randrange(len(items))]
        less = [x for x in items if x < pivot]
        equal_count = sum(1 for x in items if x == pivot)
        if k < len(less):
            items = less
        elif k < len(less) + equal_count:
            return pivot
        else:
            k -= len(less) + equal_count
            items = [x for x in items if x > pivot]


def kendall_tau(x: Sequence[float], y: Sequence[float]) -> float:
    """Kendall's tau for data without ties, in O(n log n)."""
    n = len(x)
    if n != len(y) or n < 2:
        raise ValueError("need two sequences of equal length >= 2")
    ys_by_x = [yy for _, yy in sorted(zip(x, y))]
    pairs = n * (n - 1) // 2
    discordant = count_inversions(ys_by_x)
    concordant = pairs - discordant
    return (concordant - discordant) / pairs
