"""A three-replica register under a network partition: the CAP trade-off, run.

Two designs, same interface:

* mode "cp": a read or write needs a majority of replicas in the client's
  partition; clients on the minority side get `Unavailable`. Reads and writes
  use version numbers, and any two majorities intersect, so every read sees
  the latest completed write.
* mode "ap": every replica always answers from its own copy; writes spread
  only inside the client's partition and the copies are merged on heal
  (highest version wins, ties broken by node id).

Every operation is recorded as an `Op` with call and response times so the
history can be fed to the linearizability checker.
"""
from __future__ import annotations

from typing import Any

from linearizability_check import Op


class Unavailable(Exception):
    """The replica refused to answer (CP design, minority side of a partition)."""


class PartitionedRegister:
    def __init__(self, mode: str, n: int = 3, initial: Any = None):
        if mode not in ("cp", "ap"):
            raise ValueError("mode must be 'cp' or 'ap'")
        self.mode = mode
        self.n = n
        self.copies: list[tuple[int, int, Any]] = [(0, 0, initial)] * n   # (version, writer node, value)
        self.groups: list[set[int]] = [set(range(n))]
        self.history: list[Op] = []
        self.refused = 0
        self.clock = 0.0

    def partition(self, *groups: set[int]) -> None:
        if sorted(i for g in groups for i in g) != list(range(self.n)):
            raise ValueError("groups must cover every node exactly once")
        self.groups = [set(g) for g in groups]

    def heal(self) -> None:
        merged = max(self.copies, key=lambda c: (c[0], c[1]))
        self.copies = [merged] * self.n
        self.groups = [set(range(self.n))]

    def _group_of(self, node: int) -> set[int]:
        return next(g for g in self.groups if node in g)

    def _tick(self) -> tuple[float, float]:
        call, ret = self.clock, self.clock + 1.0
        self.clock += 2.0
        return call, ret

    def write(self, client: str, node: int, value: Any) -> None:
        call, ret = self._tick()
        group = self._group_of(node)
        if self.mode == "cp" and 2 * len(group) <= self.n:
            self.refused += 1
            raise Unavailable(f"node {node} is in a minority partition")
        version = max(self.copies[i][0] for i in group) + 1
        for i in group:
            self.copies[i] = (version, node, value)
        self.history.append(Op(client, "write", value, None, call, ret))

    def read(self, client: str, node: int) -> Any:
        call, ret = self._tick()
        group = self._group_of(node)
        if self.mode == "cp":
            if 2 * len(group) <= self.n:
                self.refused += 1
                raise Unavailable(f"node {node} is in a minority partition")
            value = max((self.copies[i] for i in group), key=lambda c: (c[0], c[1]))[2]
        else:
            value = self.copies[node][2]
        self.history.append(Op(client, "read", None, value, call, ret))
        return value
