"""Step-counting search functions from chapter 1.1 (Complexity and Big-O)."""
from __future__ import annotations

from typing import Sequence, TypeVar

T = TypeVar("T")


def linear_search(items: Sequence[T], target: T) -> tuple[int, int]:
    """Return (index or -1, number of comparisons)."""
    steps = 0
    for i, x in enumerate(items):
        steps += 1
        if x == target:
            return i, steps
    return -1, steps


def binary_search(sorted_items: Sequence[T], target: T) -> tuple[int, int]:
    """Items must be sorted ascending. Return (index or -1, comparisons)."""
    lo, hi, steps = 0, len(sorted_items) - 1, 0
    while lo <= hi:
        mid = (lo + hi) // 2
        steps += 1
        if sorted_items[mid] == target:
            return mid, steps
        if sorted_items[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1, steps


def count_duplicate_pairs(items: Sequence[T]) -> tuple[int, int]:
    """Compare every pair once. Return (number of equal pairs, comparisons)."""
    pairs, steps = 0, 0
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            steps += 1
            if items[i] == items[j]:
                pairs += 1
    return pairs, steps
