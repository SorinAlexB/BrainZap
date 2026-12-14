"""Derived data and the dual-write problem: why systems are unbundled around a log.

Two stores that must hold the same value (say a database and a search index)
are updated by two clients. Dual writes: each client writes to each store
itself. Log-based: clients append to one log and each store applies the log in
order. `dual_write_outcomes` enumerates every interleaving of the steps.
"""
from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Callable
from typing import Any


def interleavings(a: list, b: list):
    """All merges of two step lists that keep the order inside each list."""
    n, m = len(a), len(b)
    for positions in itertools.combinations(range(n + m), n):
        pos = set(positions)
        ia, ib = iter(a), iter(b)
        yield [next(ia) if i in pos else next(ib) for i in range(n + m)]


def dual_write_outcomes() -> Counter:
    """Client 1 writes value 1 to store A then B; client 2 writes 2 to A then B. Count final (A, B) over all 6 interleavings."""
    c1 = [("A", 1), ("B", 1)]
    c2 = [("A", 2), ("B", 2)]
    out: Counter = Counter()
    for order in interleavings(c1, c2):
        stores = {"A": None, "B": None}
        for store, value in order:
            stores[store] = value
        out[(stores["A"], stores["B"])] += 1
    return out


def log_based_outcomes() -> Counter:
    """Both clients append to one log (one atomic step each); the stores apply the log in order."""
    out: Counter = Counter()
    for order in itertools.permutations([1, 2]):
        log = list(order)
        a = b = None
        for v in log:
            a = v
        for v in log:
            b = v
        out[(a, b)] += 1
    return out


class DerivedView:
    """A view computed by folding a function over a log. Rebuild it by replaying the log."""
    def __init__(self, fold: Callable[[Any, Any], Any], initial: Callable[[], Any]):
        self.fold, self.initial = fold, initial
        self.state = initial()
        self.position = 0

    def catch_up(self, log: list) -> None:
        for rec in log[self.position:]:
            self.state = self.fold(self.state, rec)
        self.position = len(log)

    def rebuild(self, log: list) -> None:
        self.state, self.position = self.initial(), 0
        self.catch_up(log)


def index_fold_v1(index: dict[str, set[int]], rec: tuple[int, str]) -> dict[str, set[int]]:
    """Inverted index, case-sensitive (the buggy first version)."""
    doc, text = rec
    for w in text.split():
        index.setdefault(w, set()).add(doc)
    return index


def index_fold_v2(index: dict[str, set[int]], rec: tuple[int, str]) -> dict[str, set[int]]:
    """Inverted index that lowercases words (the fixed version)."""
    doc, text = rec
    for w in text.lower().split():
        index.setdefault(w, set()).add(doc)
    return index
