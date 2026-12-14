"""Reference solutions for the chapter 15.5 exercises.

Exercise 6 (written part). An LWW register keeps the write with the larger (timestamp, replica id)
stamp. It converges, but when two writes are concurrent one is silently discarded, and when a
replica's clock runs behind, a causally later write can lose to an earlier one: both lose data.

Exercise 5 (written part). A write that reached fewer than w replicas is
reported as failed, but it is not rolled back on the replicas it did reach. A
later read may see it or not depending on which r replicas answer, so a failed
write can become visible and then vanish again. Quorum reads promise nothing
about writes that did not reach w replicas.
"""
from __future__ import annotations

import itertools
import math

from replication_sim import LeaderlessStore, vv_compare


def lost_writes_sync_vs_async(write_rate: float, lag: float) -> tuple[float, float]:
    """Expected confirmed writes lost when the leader crashes and the follower
    with replication lag `lag` seconds is promoted.

    Asynchronous: the follower is missing the last `lag` seconds of writes, so
    write_rate * lag. Synchronous: the leader confirmed a write only after the
    follower had it, so 0. Returns (asynchronous, synchronous)."""
    if write_rate < 0 or lag < 0:
        raise ValueError("write_rate and lag must be non-negative")
    return write_rate * lag, 0.0


def min_write_quorum(n: int, r: int) -> int:
    """Smallest w with w + r > n (so that every read quorum sees the latest write)."""
    if not 1 <= r <= n:
        raise ValueError("need 1 <= r <= n")
    return n - r + 1


def quorum_availability(n: int, w: int, r: int, p_up: float) -> tuple[float, float]:
    """Probability that a write quorum, and a read quorum, are available when
    each of the n replicas is independently up with probability p_up."""
    def at_least(k: int) -> float:
        return sum(math.comb(n, j) * p_up**j * (1 - p_up) ** (n - j) for j in range(k, n + 1))
    return at_least(w), at_least(r)


def causal_order_is_respected(applied_order: list[str], depends_on: dict[str, str]) -> bool:
    """Consistent prefix check: every write appears after the write it depends on.
    `depends_on` maps a write to the write it was made in reply to."""
    pos = {w: i for i, w in enumerate(applied_order)}
    return all(dep in pos and pos[dep] < pos[w] for w, dep in depends_on.items() if w in pos)


def count_concurrent_pairs(vectors: list[dict[str, int]]) -> int:
    """Number of unordered pairs of version vectors that are concurrent."""
    return sum(vv_compare(a, b) == "concurrent" for a, b in itertools.combinations(vectors, 2))


def failed_write_visibility(n: int, w: int, r: int, reached: int) -> float:
    """Fraction of all r-replica read sets that return the new value after a
    write that reached only `reached` < w replicas (and so was reported failed)."""
    if reached >= w:
        raise ValueError("this write would have succeeded")
    store = LeaderlessStore(n, w, r)
    store.write("x", "old", reached=list(range(n)))
    # A real client library would report failure; the replicas that got the
    # write keep it (nothing rolls it back).
    for i in range(reached):
        store.replicas[i]["x"] = (2, "new")
    sets = list(itertools.combinations(range(n), r))
    seen_new = sum(store.read("x", list(s), repair=False) == "new" for s in sets)
    return seen_new / len(sets)


def lww_register_loses(ts_first: float, ts_second: float) -> tuple[object, bool]:
    """Replica A writes "old" at ts_first; B reads it, then writes "new" (causally later) at
    ts_second on its own clock. Returns (merged value, whether the later write survived)."""
    from crdt_sim import LWWRegister
    a, b = LWWRegister(), LWWRegister()
    a.set("old", ts_first, "A")
    b = b.merge(a)                     # B has seen A's write ...
    b.set("new", ts_second, "B")       # ... and overwrites it afterwards, according to its own clock
    merged = a.merge(b)
    return merged.value, merged.value == "new"
