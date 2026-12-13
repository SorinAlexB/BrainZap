"""Reference solutions for the chapter 1.2 exercises.

Exercise 1. One pass with a stack: O(n) time, O(n) memory in the worst case
(a string of only opening brackets).

Exercise 2 (written). With growth factor r = 1.5, the capacities just before
each resize form a geometric series ending below n: c, c/r, c/r^2, ... with
c < n. Their sum is below n * (1 + 1/r + 1/r^2 + ...) = n * r / (r - 1) = 3n.
So the total number of copies is O(n), at most about 3n (2n for r = 2).
`growth_copies` counts them: for n = 1,000 it gives 2.12n, for n = 1,000,000
2.10n, and the ratio approaches (but stays below) 3 just after a resize.

Exercise 6 (trie). A node per distinct prefix, each with a counter of the words
that pass through it. `add` walks one node per character and bumps counters;
`count_prefix` walks the prefix and reads one counter. Both cost O(length), and
a prefix that is not in the trie costs at most that many steps and returns 0.
"""
from __future__ import annotations

import heapq
import math
from typing import Any, Hashable


def balanced(text: str) -> bool:
    """True if every bracket in `text` is closed by its match, in order."""
    pairs = {")": "(", "]": "[", "}": "{"}
    stack: list[str] = []
    for ch in text:
        if ch in "([{":
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack.pop() != pairs[ch]:
                return False
    return not stack


def growth_copies(n: int, factor: float = 1.5) -> int:
    """Total element copies for n appends to an array that grows by `factor`."""
    capacity, size, copies = 1, 0, 0
    for _ in range(n):
        if size == capacity:
            copies += size
            capacity = max(capacity + 1, math.ceil(capacity * factor))
        size += 1
    return copies


class LRUCache:
    """Least-recently-used cache. A dict keeps keys in order of last use."""

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = capacity
        self._d: dict[Hashable, Any] = {}

    def get(self, key: Hashable) -> Any:
        if key not in self._d:
            return None
        value = self._d.pop(key)      # O(1): remove ...
        self._d[key] = value          # ... and re-insert at the "most recent" end
        return value

    def put(self, key: Hashable, value: Any) -> None:
        if key in self._d:
            self._d.pop(key)
        elif len(self._d) == self.capacity:
            oldest = next(iter(self._d))   # first key = least recently used
            del self._d[oldest]
        self._d[key] = value

    def keys(self) -> list[Hashable]:
        """Keys from least to most recently used."""
        return list(self._d)


def merge_sorted(lists: list[list[Any]]) -> list[Any]:
    """Merge k sorted lists in O(N log k) with a heap of (value, list index, position)."""
    heap = [(lst[0], i, 0) for i, lst in enumerate(lists) if lst]
    heapq.heapify(heap)
    out = []
    while heap:
        value, i, pos = heapq.heappop(heap)
        out.append(value)
        if pos + 1 < len(lists[i]):
            heapq.heappush(heap, (lists[i][pos + 1], i, pos + 1))
    return out


class RunningMedian:
    """Median of a stream: a max-heap for the low half, a min-heap for the high half."""

    def __init__(self) -> None:
        self._low: list[float] = []    # max-heap via negated values
        self._high: list[float] = []   # min-heap

    def add(self, x: float) -> None:
        if not self._low or x <= -self._low[0]:
            heapq.heappush(self._low, -x)
        else:
            heapq.heappush(self._high, x)
        # Rebalance so that len(low) == len(high) or len(low) == len(high) + 1.
        if len(self._low) > len(self._high) + 1:
            heapq.heappush(self._high, -heapq.heappop(self._low))
        elif len(self._high) > len(self._low):
            heapq.heappush(self._low, -heapq.heappop(self._high))

    def median(self) -> float:
        if not self._low:
            raise ValueError("median of empty stream")
        if len(self._low) > len(self._high):
            return -self._low[0]
        return (-self._low[0] + self._high[0]) / 2


class PrefixCounter:
    """A trie of words: `count_prefix(p)` is how many stored words start with p.

    Each node is a dict from character to child node, plus a counter of how many
    inserted words pass through it. Insert and query cost O(length of the word
    or prefix), whatever the number of words.
    """

    def __init__(self) -> None:
        self._root: dict[str, Any] = {"count": 0, "kids": {}}

    def add(self, word: str) -> None:
        node = self._root
        node["count"] += 1
        for ch in word:
            node = node["kids"].setdefault(ch, {"count": 0, "kids": {}})
            node["count"] += 1

    def count_prefix(self, prefix: str) -> int:
        node = self._root
        for ch in prefix:
            node = node["kids"].get(ch)
            if node is None:
                return 0
        return node["count"]
