"""Partitioning (sharding) simulations for chapter 15.6.

Key-range and hash partitioning, skew, consistent hashing with virtual nodes,
fixed-partition rebalancing, secondary indexes and scatter-gather top-k.
Everything is deterministic: keys are hashed with BLAKE2b, never Python's
salted built-in hash().
"""
from __future__ import annotations

import bisect
import hashlib
import heapq
from collections import Counter, defaultdict
from typing import Callable, Hashable, Iterable, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Hashing and measuring balance
# ---------------------------------------------------------------------------


def stable_hash(key: Hashable | str | bytes, bits: int = 64) -> int:
    """Deterministic hash of `key` into [0, 2**bits). Same value in every process."""
    data = key if isinstance(key, bytes) else str(key).encode()
    digest = hashlib.blake2b(data, digest_size=8).digest()
    return int.from_bytes(digest, "big") >> (64 - bits)


def load_counts(assignment: Iterable[int], n_partitions: int) -> list[int]:
    """How many keys (or requests) each partition receives."""
    counts = [0] * n_partitions
    for p in assignment:
        counts[p] += 1
    return counts


def imbalance(counts: Sequence[float]) -> float:
    """Max load divided by mean load. 1.0 is perfect balance; 4.0 means the
    busiest partition carries four times its fair share."""
    mean = sum(counts) / len(counts)
    return max(counts) / mean if mean else 0.0


# ---------------------------------------------------------------------------
# Key-range and hash partitioning
# ---------------------------------------------------------------------------


class RangePartitioner:
    """Partition i holds keys k with boundaries[i-1] <= k < boundaries[i].

    `boundaries` is a sorted list of n - 1 split points for n partitions.
    """

    def __init__(self, boundaries: Sequence):
        if list(boundaries) != sorted(boundaries):
            raise ValueError("boundaries must be sorted")
        self.boundaries = list(boundaries)

    @property
    def n_partitions(self) -> int:
        return len(self.boundaries) + 1

    def partition_of(self, key) -> int:
        return bisect.bisect_right(self.boundaries, key)

    def partitions_for_range(self, lo, hi) -> range:
        """Partitions that can hold keys in [lo, hi]. A range scan touches only
        these: the advantage of key-range partitioning."""
        return range(self.partition_of(lo), self.partition_of(hi) + 1)


def quantile_boundaries(sample: Sequence, n_partitions: int) -> list:
    """Split points that give each partition about the same number of sample keys
    (equal-depth boundaries). Real systems choose boundaries this way, or split
    dynamically, because evenly spaced boundaries are wrong for skewed keys."""
    ordered = sorted(sample)
    return [ordered[(i * len(ordered)) // n_partitions] for i in range(1, n_partitions)]


def hash_partition(key, n_partitions: int) -> int:
    """hash(key) mod n. Spreads keys evenly, destroys key order."""
    return stable_hash(key) % n_partitions


def hash_range_partition(key, n_partitions: int, bits: int = 32) -> int:
    """Cassandra/MongoDB-style: split the *hash space* into n equal contiguous
    ranges and map the key's hash into one of them."""
    return stable_hash(key, bits) * n_partitions >> bits


def compound_key(first, second) -> tuple:
    """Cassandra-style compound key: the first part is hashed to choose the
    partition, the second keeps rows sorted inside it."""
    return (first, second)


def compound_partition(key: tuple, n_partitions: int) -> int:
    return hash_partition(key[0], n_partitions)


# ---------------------------------------------------------------------------
# Skew and hot keys
# ---------------------------------------------------------------------------


def zipf_probabilities(n_keys: int, exponent: float = 1.0) -> np.ndarray:
    """P(key of rank r) proportional to 1 / r**exponent, r = 1..n_keys."""
    w = 1.0 / np.arange(1, n_keys + 1) ** exponent
    return w / w.sum()


def sample_zipf_requests(n_requests: int, n_keys: int, exponent: float, seed: int) -> np.ndarray:
    """Key ids (0 = hottest) for a stream of requests."""
    rng = np.random.default_rng(seed)
    return rng.choice(n_keys, size=n_requests, p=zipf_probabilities(n_keys, exponent))


def salted_requests(keys: np.ndarray, hot_key: int, n_salts: int, seed: int) -> list[str]:
    """Hot-key splitting: writes to `hot_key` get a random suffix 0..n_salts-1
    ("k0#3"), so they land on up to n_salts partitions. Other keys are untouched."""
    rng = np.random.default_rng(seed)
    out = []
    for k in keys:
        if k == hot_key:
            out.append(f"k{k}#{int(rng.integers(n_salts))}")
        else:
            out.append(f"k{k}")
    return out


def read_fanout_of_salted_key(n_salts: int) -> int:
    """Reading a split key must query all its sub-keys and merge: the price of splitting."""
    return n_salts


# ---------------------------------------------------------------------------
# Consistent hashing with virtual nodes
# ---------------------------------------------------------------------------


class HashRing:
    """Consistent hashing ring (Karger et al. 1997) with virtual nodes.

    Each node places `vnodes` points on a ring of 2**64 positions. A key belongs
    to the first point clockwise from hash(key). Adding or removing a node only
    moves the keys next to its points.
    """

    RING = 1 << 64

    def __init__(self, nodes: Iterable[str] = (), vnodes: int = 100):
        self.vnodes = vnodes
        self._points: list[int] = []
        self._owner: dict[int, str] = {}
        self.nodes: set[str] = set()
        for n in nodes:
            self.add_node(n)

    def add_node(self, node: str) -> None:
        if node in self.nodes:
            raise ValueError(f"{node} already in ring")
        self.nodes.add(node)
        for i in range(self.vnodes):
            p = stable_hash(f"{node}#{i}")
            self._owner[p] = node
            bisect.insort(self._points, p)

    def remove_node(self, node: str) -> None:
        self.nodes.remove(node)
        keep = [p for p in self._points if self._owner[p] != node]
        for p in self._points:
            if self._owner[p] == node:
                del self._owner[p]
        self._points = keep

    def node_for(self, key) -> str:
        if not self._points:
            raise LookupError("empty ring")
        i = bisect.bisect_right(self._points, stable_hash(key))
        return self._owner[self._points[i % len(self._points)]]

    def preference_list(self, key, n: int) -> list[str]:
        """The first n distinct nodes clockwise from the key: where Dynamo-style
        systems put the n replicas of a key."""
        n = min(n, len(self.nodes))
        i = bisect.bisect_right(self._points, stable_hash(key))
        found: list[str] = []
        for step in range(len(self._points)):
            node = self._owner[self._points[(i + step) % len(self._points)]]
            if node not in found:
                found.append(node)
                if len(found) == n:
                    break
        return found

    def shares(self) -> dict[str, float]:
        """Exact fraction of the ring each node owns (no sampling needed)."""
        out: dict[str, float] = defaultdict(float)
        pts = self._points
        for i, p in enumerate(pts):
            prev = pts[i - 1]                       # i = 0 wraps to the last point
            arc = (p - prev) % self.RING if len(pts) > 1 else self.RING
            out[self._owner[p]] += arc / self.RING
        return dict(out)


def moved_fraction(keys: Sequence, before: Callable, after: Callable) -> float:
    """Fraction of keys whose owner changes between two placement functions."""
    return sum(before(k) != after(k) for k in keys) / len(keys)


# ---------------------------------------------------------------------------
# A fixed number of partitions, reassigned between nodes
# ---------------------------------------------------------------------------


class FixedPartitionCluster:
    """Many more partitions than nodes. A key's partition never changes
    (hash(key) mod n_partitions); only the partition-to-node map does.
    Rebalancing moves whole partitions and nothing else."""

    def __init__(self, n_partitions: int, nodes: Sequence[str]):
        self.n_partitions = n_partitions
        self.assignment: dict[int, str] = {p: nodes[p % len(nodes)] for p in range(n_partitions)}

    def partition_of(self, key) -> int:
        return stable_hash(key) % self.n_partitions

    def node_for(self, key) -> str:
        return self.assignment[self.partition_of(key)]

    def partitions_per_node(self) -> dict[str, int]:
        return dict(Counter(self.assignment.values()))

    def add_node(self, node: str) -> list[int]:
        """Steal partitions, one at a time from the currently fullest node, until
        the newcomer holds its fair share. Returns the partitions moved."""
        counts = Counter(self.assignment.values())
        counts[node] = 0
        target = self.n_partitions // len(counts)
        moved: list[int] = []
        while counts[node] < target:
            donor = max((n for n in counts if n != node), key=lambda n: (counts[n], n))
            p = max(q for q, n in self.assignment.items() if n == donor)
            self.assignment[p] = node
            counts[donor] -= 1
            counts[node] += 1
            moved.append(p)
        return moved

    def remove_node(self, node: str) -> list[int]:
        """Hand the leaving node's partitions to the emptiest remaining nodes."""
        counts = Counter(v for v in self.assignment.values() if v != node)
        moved = sorted(p for p, n in self.assignment.items() if n == node)
        for p in moved:
            target = min(counts, key=lambda n: (counts[n], n))
            self.assignment[p] = target
            counts[target] += 1
        return moved


# ---------------------------------------------------------------------------
# Secondary indexes
# ---------------------------------------------------------------------------


class DocumentPartitionedIndex:
    """Local secondary index: each partition indexes only its own documents.

    A write touches one partition. A read by attribute must ask every partition
    (scatter-gather) because matching documents can be anywhere.
    """

    def __init__(self, n_partitions: int):
        self.n = n_partitions
        self.docs: list[dict[int, dict]] = [{} for _ in range(n_partitions)]
        self.index: list[dict[str, set[int]]] = [defaultdict(set) for _ in range(n_partitions)]

    def put(self, doc_id: int, attrs: dict[str, str]) -> int:
        """Store a document; returns the number of partitions written."""
        p = hash_partition(doc_id, self.n)
        self.docs[p][doc_id] = attrs
        for field, value in attrs.items():
            self.index[p][f"{field}={value}"].add(doc_id)
        return 1

    def query(self, field: str, value: str) -> tuple[set[int], int]:
        """Returns (matching doc ids, partitions contacted)."""
        term = f"{field}={value}"
        hits: set[int] = set()
        for p in range(self.n):
            hits |= self.index[p].get(term, set())
        return hits, self.n


class TermPartitionedIndex:
    """Global secondary index, itself partitioned by term.

    A read by attribute contacts one index partition. A write touches the
    document's partition plus one index partition per attribute: more work,
    and in real systems often applied asynchronously.
    """

    def __init__(self, n_partitions: int):
        self.n = n_partitions
        self.docs: list[dict[int, dict]] = [{} for _ in range(n_partitions)]
        self.index: list[dict[str, set[int]]] = [defaultdict(set) for _ in range(n_partitions)]

    def put(self, doc_id: int, attrs: dict[str, str]) -> int:
        """Returns the number of distinct partitions written (document + index)."""
        touched = {("doc", hash_partition(doc_id, self.n))}
        self.docs[hash_partition(doc_id, self.n)][doc_id] = attrs
        for field, value in attrs.items():
            term = f"{field}={value}"
            ip = hash_partition(term, self.n)
            self.index[ip][term].add(doc_id)
            touched.add(("index", ip))
        return len(touched)

    def query(self, field: str, value: str) -> tuple[set[int], int]:
        term = f"{field}={value}"
        ip = hash_partition(term, self.n)
        return set(self.index[ip].get(term, set())), 1


def scatter_gather_top_k(shards: Sequence[Sequence[tuple[float, int]]], k: int) -> list[tuple[float, int]]:
    """Each shard returns its own k best (score, id) pairs; the coordinator merges.

    Exact: any global top-k item is in the top k of its own shard. This is how
    a sharded vector or search index answers a query.
    """
    partial = [heapq.nlargest(k, shard) for shard in shards]
    return heapq.nlargest(k, (item for part in partial for item in part))


# ---------------------------------------------------------------------------
# ML tie-in: deterministic hash-based split
# ---------------------------------------------------------------------------


def hash_split(key, test_fraction: float = 0.2) -> str:
    """'train' or 'test' decided only by the key. The split does not change when
    rows are added, removed or reordered (unlike a shuffled index split)."""
    return "test" if stable_hash(key) / 2**64 < test_fraction else "train"
