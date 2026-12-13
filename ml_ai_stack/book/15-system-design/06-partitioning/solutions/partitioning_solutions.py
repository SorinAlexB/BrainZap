"""Reference solutions for the chapter 15.6 exercises.

Exercise 1 (written). Going from 10 to 20 nodes with `hash mod n`: residues r in
one period of lcm(10, 20) = 20 stay when r mod 10 == r mod 20, i.e. r < 10, so
half the keys stay and half move. Half is also the minimum that must move,
because the 10 new nodes must end up with half of the data: doubling is the one
case where mod-N happens to be optimal. Adding a single node is the bad case.

Exercise 2 (written). The hot key alone exceeds a fair share 1/P once P > 1/s
= H_n, about 9.79 for n = 10,000, so for P >= 10. The busiest partition carries
at least s + (1 - s)/P, so the imbalance is at least s*P + (1 - s), which grows
with P: more partitions only make the hot key a larger multiple of the fair
share. A single key cannot be split by any hash; only splitting the key helps.

Exercise 3 (written). A rendezvous lookup hashes the key with every node and
takes the maximum: O(N) work per lookup, against O(log(N v)) for a ring.
Its advantage is simplicity (no ring state) and perfect minimal movement.

Exercise 4 (written). With fixed partitions a larger machine is simply given more
partitions in the assignment table, no change to the hashing.

Exercise 5 (written). Splitting at the median leaves two half-full partitions.
With random inserts the fill averages about ln 2 = 69%; with increasing keys
all inserts go to the last partition, so every partition left behind stays
half full. A system can split at the insertion point instead of the median when
it sees sequential inserts (the same trick as B-tree "right-edge" splits).
"""
from __future__ import annotations

import bisect
from math import gcd

import numpy as np

from partitioning_sim import HashRing, stable_hash


def mod_n_moved_fraction(a: int, b: int) -> float:
    """Exact fraction of uniform keys whose partition changes from mod a to mod b."""
    period = a * b // gcd(a, b)
    stay = sum(1 for r in range(period) if r % a == r % b)
    return 1.0 - stay / period


def top_key_share(n_keys: int, exponent: float = 1.0) -> float:
    """Share of requests going to the most popular key in a Zipf workload."""
    return float(1.0 / np.sum(1.0 / np.arange(1, n_keys + 1) ** exponent))


def hot_partition_load_bound(share: float, n_partitions: int) -> float:
    """Lower bound on the busiest partition's share of load: the hot key plus an
    even split of everything else."""
    return share + (1.0 - share) / n_partitions


class RendezvousHash:
    """Highest-random-weight hashing (Thaler and Ravishankar 1998)."""

    def __init__(self, nodes):
        self.nodes = list(nodes)

    def node_for(self, key) -> str:
        return max(self.nodes, key=lambda n: stable_hash(f"{n}|{key}"))

    def add_node(self, node: str) -> None:
        self.nodes.append(node)

    def remove_node(self, node: str) -> None:
        self.nodes.remove(node)


def weighted_ring(weights: dict[str, float], base_vnodes: int) -> HashRing:
    """A ring in which each node gets round(weight * base_vnodes) points."""
    ring = HashRing(vnodes=base_vnodes)
    for node, w in weights.items():
        ring.nodes.add(node)
        for i in range(round(w * base_vnodes)):
            p = stable_hash(f"{node}#{i}")
            ring._owner[p] = node
            bisect.insort(ring._points, p)
    return ring


class DynamicRangePartitions:
    """Range partitions that split at the median when they exceed max_size."""

    def __init__(self, max_size: int):
        if max_size < 2:
            raise ValueError("max_size must be at least 2")
        self.max_size = max_size
        self.parts: list[list] = [[]]
        self.lows: list = []          # lows[i] is the first key of partition i + 1

    def insert(self, key) -> None:
        i = bisect.bisect_right(self.lows, key)
        bisect.insort(self.parts[i], key)
        if len(self.parts[i]) > self.max_size:
            part = self.parts[i]
            mid = len(part) // 2
            self.parts[i:i + 1] = [part[:mid], part[mid:]]
            self.lows.insert(i, part[mid])

    def partition_sizes(self) -> list[int]:
        return [len(p) for p in self.parts]

    def boundaries(self) -> list:
        return list(self.lows)

    def range_scan(self, lo, hi) -> list:
        first, last = bisect.bisect_right(self.lows, lo), bisect.bisect_right(self.lows, hi)
        out = []
        for part in self.parts[first:last + 1]:
            out.extend(k for k in part if lo <= k <= hi)
        return out
