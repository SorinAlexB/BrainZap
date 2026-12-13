"""Recursion and sorting from scratch, for chapter 1.3.

Every sort returns (sorted copy, number of comparisons between items), so the
comparison counts can be checked against the formulas in the chapter.
"""
from __future__ import annotations

import random
from typing import Any, Sequence


def factorial(n: int) -> int:
    """n! by recursion: base case n <= 1, recursive case n * (n-1)!."""
    if n < 0:
        raise ValueError("n must be >= 0")
    if n <= 1:
        return 1
    return n * factorial(n - 1)


def depth(n: int) -> int:
    """Recurse n levels deep and return n; used to show the recursion limit."""
    return 0 if n == 0 else 1 + depth(n - 1)


def binary_search_rec(a: Sequence[Any], target: Any, lo: int = 0, hi: int | None = None) -> int:
    """Index of target in sorted a, or -1. Each call halves the range."""
    if hi is None:
        hi = len(a) - 1
    if lo > hi:
        return -1
    mid = (lo + hi) // 2
    if a[mid] == target:
        return mid
    if a[mid] < target:
        return binary_search_rec(a, target, mid + 1, hi)
    return binary_search_rec(a, target, lo, mid - 1)


def insertion_sort(a: Sequence[Any]) -> tuple[list[Any], int]:
    """Grow a sorted prefix, inserting each new item into place. O(n^2) worst case."""
    out = list(a)
    comps = 0
    for i in range(1, len(out)):
        x = out[i]
        j = i - 1
        while j >= 0:
            comps += 1
            if out[j] > x:
                out[j + 1] = out[j]
                j -= 1
            else:
                break
        out[j + 1] = x
    return out, comps


def merge(left: list[Any], right: list[Any]) -> tuple[list[Any], int]:
    """Merge two sorted lists. Stable: on ties, the item from `left` goes first."""
    out, i, j, comps = [], 0, 0, 0
    while i < len(left) and j < len(right):
        comps += 1
        if left[i] <= right[j]:
            out.append(left[i])
            i += 1
        else:
            out.append(right[j])
            j += 1
    out.extend(left[i:])
    out.extend(right[j:])
    return out, comps


def merge_sort(a: Sequence[Any]) -> tuple[list[Any], int]:
    """Split in half, sort each half recursively, merge. Theta(n log n) always."""
    if len(a) <= 1:
        return list(a), 0
    mid = len(a) // 2
    left, c1 = merge_sort(a[:mid])
    right, c2 = merge_sort(a[mid:])
    merged, c3 = merge(left, right)
    return merged, c1 + c2 + c3


def quicksort(a: Sequence[Any], rng: random.Random | None = None) -> tuple[list[Any], int]:
    """Pick a pivot, split into < pivot, == pivot, > pivot, recurse on the outer parts.

    With rng=None the first item is the pivot (worst case on sorted input);
    with an rng the pivot is random (expected O(n log n) on every input).
    Each item is compared with the pivot once per partition step; we count
    that as one comparison.
    """
    if len(a) <= 1:
        return list(a), 0
    pivot = a[rng.randrange(len(a))] if rng else a[0]
    less, equal, greater = [], [], []
    for x in a:
        if x < pivot:
            less.append(x)
        elif x == pivot:
            equal.append(x)
        else:
            greater.append(x)
    comps = len(a) - 1     # every item except the pivot itself is compared once
    s1, c1 = quicksort(less, rng)
    s2, c2 = quicksort(greater, rng)
    return s1 + equal + s2, comps + c1 + c2
