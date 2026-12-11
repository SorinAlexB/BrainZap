"""MapReduce in pure Python: map, combine, partition, sort, group, reduce, and three joins.

`run_job` is an in-process model of one MapReduce job. Map tasks run over input
splits. Their output is (optionally) combined, then each pair is routed to a
reducer by a stable hash of its grouping key, each reducer sorts what it
received, groups it, and calls the reduce function once per group. Nothing runs
in parallel and nothing touches a disk; what the model keeps are the *counts*
(records shuffled, records per reducer) that explain real behaviour.
"""
from __future__ import annotations

import itertools
import zlib
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any


def stable_hash(key: Any) -> int:
    """A hash that is the same in every run (Python's built-in str hash is salted per process)."""
    return zlib.crc32(repr(key).encode())


@dataclass
class JobStats:
    map_input: int = 0
    map_output: int = 0            # pairs emitted by mappers
    shuffled: int = 0              # pairs sent over the "network" after the combiner
    reducer_load: list[int] = field(default_factory=list)   # pairs received per reducer
    output: int = 0

    @property
    def imbalance(self) -> float:
        """Heaviest reducer divided by the average reducer (1.0 = perfectly even)."""
        mean = sum(self.reducer_load) / len(self.reducer_load) if self.reducer_load else 0
        return max(self.reducer_load) / mean if mean else 0.0


def run_job(splits: list[list], mapper: Callable[[Any], Iterable[tuple[Any, Any]]],
            reducer: Callable[[Any, Iterable[Any]], Iterable[Any]], n_reducers: int = 4,
            combiner: Callable[[Any, list[Any]], Iterable[Any]] | None = None,
            group_key: Callable[[Any], Any] = lambda k: k) -> tuple[list[Any], JobStats]:
    """Run one job. Returns (output records in reducer order, stats).

    mapper(record) yields (key, value). reducer(group, values) yields output
    records, where `values` are the values of the group in key order.
    combiner(key, values) runs inside each map task and yields replacement
    values for that key; it must not change the final result (see exercises).
    group_key lets keys be sorted by the full key but grouped by a prefix: this
    is the "secondary sort" used by the sort-merge join.
    """
    stats = JobStats(reducer_load=[0] * n_reducers)
    inbox: list[list[tuple[Any, Any]]] = [[] for _ in range(n_reducers)]
    for split in splits:
        local: dict[Any, list[Any]] = defaultdict(list)
        for record in split:
            stats.map_input += 1
            for k, v in mapper(record):
                stats.map_output += 1
                local[k].append(v)
        for k, values in local.items():
            for v in (combiner(k, values) if combiner else values):
                inbox[stable_hash(group_key(k)) % n_reducers].append((k, v))
                stats.shuffled += 1
    out: list[Any] = []
    for r, pairs in enumerate(inbox):
        stats.reducer_load[r] = len(pairs)
        pairs.sort(key=lambda kv: kv[0])                      # the sort of the shuffle (stable: equal keys keep arrival order)
        for g, run in itertools.groupby(pairs, key=lambda kv: group_key(kv[0])):
            out.extend(reducer(g, (v for _, v in run)))
    stats.output = len(out)
    return out, stats


# ---------- classic jobs ----------
def word_count(splits: list[list[str]], n_reducers: int = 4, combine: bool = False) -> tuple[dict[str, int], JobStats]:
    out, stats = run_job(
        splits,
        mapper=lambda line: ((w, 1) for w in line.split()),
        reducer=lambda w, ones: [(w, sum(ones))],
        n_reducers=n_reducers,
        combiner=(lambda w, ones: [sum(ones)]) if combine else None)
    return dict(out), stats


# ---------- joins ----------
def sort_merge_join(left: list[list], right: list[list], left_key: Callable, right_key: Callable,
                    how: str = "inner", n_reducers: int = 4, hot_keys: set | None = None,
                    salts: int = 1) -> tuple[list[tuple[Any, Any]], JobStats]:
    """Reduce-side (sort-merge) join of two datasets given as lists of input splits.

    Every record is sent to the reducer responsible for its join key. Keys are
    (join key, tag) with tag 0 for the left side and 1 for the right side, so
    each reducer sees all left records of a key *before* the right ones (secondary
    sort) and only the left side is held in memory. Put the smaller or
    deduplicated table on the left. `how` is "inner" or "left" (keep left rows with no match).

    Skew handling (`hot_keys`, `salts` > 1): records of a hot key on the right are
    spread over `salts` reducers in round-robin, and the left records of that key
    are copied to all of them. The result is unchanged; the load is evened out.
    """
    if how not in ("inner", "left"):
        raise ValueError("how must be 'inner' or 'left'")
    if how == "left" and hot_keys:
        raise ValueError("salting a left join would emit unmatched left rows once per salt")
    hot = hot_keys or set()
    counter = itertools.count()

    def mapper(tagged: tuple[int, Any]) -> Iterable[tuple[Any, Any]]:
        tag, rec = tagged
        if tag == 0:
            k = left_key(rec)
            for s in (range(salts) if k in hot else [0]):
                yield ((k, s), 0), rec
        else:
            k = right_key(rec)
            s = next(counter) % salts if k in hot else 0
            yield ((k, s), 1), rec

    def reducer(group: Any, values: Iterable[Any]) -> Iterable[tuple[Any, Any]]:
        lefts: list[Any] = []          # all left records of this key arrive first (secondary sort)
        matched = False
        for tag, rec in values:
            if tag == 0:
                lefts.append(rec)
            else:
                matched = True
                for l in lefts:
                    yield (l, rec)
        if how == "left" and not matched:
            for l in lefts:
                yield (l, None)

    tagged_splits = [[(0, r) for r in s] for s in left] + [[(1, r) for r in s] for s in right]

    def wrapped_mapper(tagged):
        for key, rec in mapper(tagged):
            yield key, (key[1], rec)

    return run_job(tagged_splits, wrapped_mapper, reducer, n_reducers, group_key=lambda k: k[0])


def broadcast_hash_join(big: list[list], small: list[Any], big_key: Callable, small_key: Callable,
                        how: str = "inner") -> tuple[list[tuple[Any, Any]], dict[str, int]]:
    """Map-side join: every map task loads the small table into a hash table, then streams its split.

    There is no shuffle and no reduce. Returns (pairs as (big record, small record), stats) where
    stats counts records read and the records copied to map tasks (one copy of the small table per task).
    """
    if how not in ("inner", "left"):
        raise ValueError("how must be 'inner' or 'left'")
    out: list[tuple[Any, Any]] = []
    for split in big:                                   # one map task per split
        table = {small_key(s): s for s in small}        # the broadcast copy (assumes unique keys)
        for rec in split:
            match = table.get(big_key(rec))
            if match is not None:
                out.append((rec, match))
            elif how == "left":
                out.append((rec, None))
    return out, {"map_tasks": len(big), "broadcast_records": len(big) * len(small), "shuffled": 0}


def partitioned_hash_join(left: list[Any], right: list[Any], left_key: Callable, right_key: Callable,
                          n_buckets: int = 4) -> list[tuple[Any, Any]]:
    """Both inputs are bucketed by the same hash of the join key; each bucket is joined by a hash table.

    Only one bucket of the left side must fit in memory at a time. Left keys may repeat.
    """
    lb: list[list[Any]] = [[] for _ in range(n_buckets)]
    rb: list[list[Any]] = [[] for _ in range(n_buckets)]
    for r in left:
        lb[stable_hash(left_key(r)) % n_buckets].append(r)
    for r in right:
        rb[stable_hash(right_key(r)) % n_buckets].append(r)
    out = []
    for i in range(n_buckets):
        table: dict[Any, list[Any]] = defaultdict(list)
        for l in lb[i]:
            table[left_key(l)].append(l)
        for r in rb[i]:
            for l in table.get(right_key(r), []):
                out.append((l, r))
    return out


def map_side_merge_join(left: list[Any], right: list[Any], left_key: Callable, right_key: Callable,
                        n_partitions: int = 4) -> list[tuple[Any, Any]]:
    """Both inputs are partitioned by the same hash and sorted by the join key (an earlier job left them
    that way). Each map task then merges one pair of partitions with two pointers, like the merge step
    of a sorted-table compaction in 15.3: no shuffle, no hash table, and memory for only a few records."""
    lp: list[list[Any]] = [[] for _ in range(n_partitions)]
    rp: list[list[Any]] = [[] for _ in range(n_partitions)]
    for r in left:
        lp[stable_hash(left_key(r)) % n_partitions].append(r)
    for r in right:
        rp[stable_hash(right_key(r)) % n_partitions].append(r)
    out = []
    for i in range(n_partitions):
        a = sorted(lp[i], key=left_key)
        b = sorted(rp[i], key=right_key)
        x = y = 0
        while x < len(a) and y < len(b):
            ka, kb = left_key(a[x]), right_key(b[y])
            if ka < kb:
                x += 1
            elif ka > kb:
                y += 1
            else:
                x2 = x
                while x2 < len(a) and left_key(a[x2]) == ka:       # all left records with this key
                    x2 += 1
                while y < len(b) and right_key(b[y]) == ka:
                    out.extend((l, b[y]) for l in a[x:x2])
                    y += 1
                x = x2
    return out
