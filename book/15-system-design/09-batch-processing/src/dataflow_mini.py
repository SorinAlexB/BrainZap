"""A miniature dataflow engine with lineage, in the style of Spark's RDDs.

A `Dataset` is a list of partitions plus a recipe (its lineage): which parent it
came from and which function to apply. Nothing is computed until `collect`.
Narrow steps (map, filter, flat_map) work partition by partition and are fused
into one stage; a wide step (`reduce_by_key`) needs a shuffle and starts a new
stage. A lost partition is recomputed from its lineage; `tasks` counts tasks,
where a fused chain of narrow steps is one task per partition (like a Spark stage).
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
from typing import Any

from mapreduce_sim import stable_hash


class Dataset:
    def __init__(self, n_parts: int, kind: str, parent: Dataset | None = None, fn: Callable | None = None,
                 source: list[list[Any]] | None = None, name: str = ""):
        self.n_parts, self.kind, self.parent, self.fn, self.source, self.name = n_parts, kind, parent, fn, source, name
        self.tasks = 0                               # tasks started at this node; fused narrow steps count once
        self.cache: dict[int, list[Any]] = {}
        self.shuffled = 0                            # records moved by a wide step (counted when it runs)

    # ----- creation -----
    @staticmethod
    def from_partitions(parts: list[list[Any]]) -> Dataset:
        return Dataset(len(parts), "source", source=parts, name="source")

    # ----- transformations (lazy) -----
    def map(self, f: Callable[[Any], Any]) -> Dataset:
        return Dataset(self.n_parts, "narrow", self, lambda rows: [f(r) for r in rows], name="map")

    def filter(self, p: Callable[[Any], bool]) -> Dataset:
        return Dataset(self.n_parts, "narrow", self, lambda rows: [r for r in rows if p(r)], name="filter")

    def flat_map(self, f: Callable[[Any], Iterable[Any]]) -> Dataset:
        return Dataset(self.n_parts, "narrow", self, lambda rows: [x for r in rows for x in f(r)], name="flat_map")

    def reduce_by_key(self, f: Callable[[Any, Any], Any], n_parts: int | None = None, combine: bool = True) -> Dataset:
        """Wide step on (key, value) records: combine inside each partition, shuffle, combine again."""
        ds = Dataset(n_parts or self.n_parts, "wide", self, f, name="reduce_by_key")
        ds.combine = combine                         # type: ignore[attr-defined]
        return ds

    # ----- execution -----
    def partition(self, i: int, use_cache: bool = True, fused: bool = False) -> list[Any]:
        """Compute partition i. `fused` means a narrow child is already running inside this task."""
        if use_cache and i in self.cache:
            return self.cache[i]
        if not fused:
            self.tasks += 1                          # one task per partition per stage, not per operator
        if self.kind == "source":
            rows = list(self.source[i])              # type: ignore[index]
        elif self.kind == "narrow":
            rows = self.fn(self.parent.partition(i, use_cache, fused=True))    # type: ignore[union-attr, misc]
        else:
            rows = self._shuffle_partition(i, use_cache)
        if use_cache:
            self.cache[i] = rows
        return rows

    def _shuffle_partition(self, j: int, use_cache: bool) -> list[Any]:
        """Output partition j of a wide step: needs *every* parent partition."""
        acc: dict[Any, Any] = {}
        for i in range(self.parent.n_parts):         # type: ignore[union-attr]
            rows = self.parent.partition(i, use_cache)   # type: ignore[union-attr]
            if self.combine:                         # type: ignore[attr-defined]
                local: dict[Any, Any] = {}
                for k, v in rows:
                    if stable_hash(k) % self.n_parts == j:
                        local[k] = self.fn(local[k], v) if k in local else v
                sent = list(local.items())
            else:
                sent = [(k, v) for k, v in rows if stable_hash(k) % self.n_parts == j]
            self.shuffled += len(sent)
            for k, v in sent:
                acc[k] = self.fn(acc[k], v) if k in acc else v
        return sorted(acc.items())

    def collect(self) -> list[Any]:
        return [r for i in range(self.n_parts) for r in self.partition(i)]

    def lose_partition(self, i: int) -> None:
        """Simulate a machine failure: every cached copy of partition i, here and upstream, is gone."""
        node: Dataset | None = self
        while node is not None:
            node.cache.pop(i, None)
            node = node.parent

    # ----- inspection -----
    def stages(self) -> list[list[str]]:
        """Lineage cut into stages: a new stage starts after every wide step. Source first."""
        chain: list[Dataset] = []
        node: Dataset | None = self
        while node is not None:
            chain.append(node)
            node = node.parent
        stages: list[list[str]] = [[]]
        for node in reversed(chain):
            if node.kind == "wide":
                stages.append([])
            stages[-1].append(node.name)
        return stages

    def total_tasks(self) -> int:
        node: Dataset | None = self
        t = 0
        while node is not None:
            t += node.tasks
            node = node.parent
        return t


def wordcount_dataflow(lines_by_partition: list[list[str]], combine: bool = True) -> Dataset:
    return (Dataset.from_partitions(lines_by_partition)
            .flat_map(lambda line: line.split())
            .map(lambda w: (w, 1))
            .reduce_by_key(lambda a, b: a + b, combine=combine))
