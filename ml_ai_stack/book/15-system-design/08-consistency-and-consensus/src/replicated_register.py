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


# ============================================ side channels and quorum registers
import random as _random
from collections import defaultdict
from dataclasses import dataclass, field


def upload_race(n_jobs: int, lag_mean: float, queue_delay_mean: float, seed: int, fix: str | None = None) -> dict:
    """A web server saves an uploaded file in an asynchronously replicated store,
    then puts "resize it" on a queue. A worker takes the message after a random
    queue delay and reads the file. The queue is a second channel that the
    store knows nothing about: it can beat replication.

    fix=None: the worker reads a random replica (the leader or a follower that
              applies the write after a random lag).
    fix="leader": the worker always reads the leader.
    fix="position": the message carries the write's log position; the worker
              waits until its replica has applied that position.
    Returns the number of jobs where the worker found no file, and the mean wait."""
    rng = _random.Random(seed)
    failures, waited = 0, 0.0
    for _ in range(n_jobs):
        lag = rng.expovariate(1 / lag_mean)               # the follower applies the write this long after the leader
        queue_delay = rng.expovariate(1 / queue_delay_mean)
        on_follower = rng.random() < 0.5
        if fix == "leader":
            continue
        if not on_follower:
            continue                                      # leader: always has the file
        if queue_delay < lag:
            if fix == "position":
                waited += lag - queue_delay
            else:
                failures += 1
    return {"failures": failures, "mean_wait": waited / n_jobs}


@dataclass
class QuorumRegister:
    """n replicas, write quorum w, read quorum r (w + r > n). Each replica holds
    (version, value). A write is sent to every replica and arrives after a
    per-replica delay; it is acknowledged when w replicas have applied it. A
    read asks r chosen replicas and returns the highest version it sees. With
    `read_repair` the reader first writes that value back to the replicas it
    asked (synchronously, before returning), as in read repair of 15.5."""
    n: int = 3
    w: int = 2
    r: int = 2
    read_repair: bool = False
    state: list[tuple[int, object]] = field(default_factory=list)
    pending: list[tuple[float, int, int, object]] = field(default_factory=list)   # (arrival time, replica, version, value)
    history: list[Op] = field(default_factory=list)
    next_version: int = 1

    def __post_init__(self) -> None:
        self.state = [(0, None)] * self.n

    def _advance(self, t: float) -> None:
        due = sorted(p for p in self.pending if p[0] <= t)
        self.pending = [p for p in self.pending if p[0] > t]
        for _, i, version, value in due:
            if version > self.state[i][0]:                 # an old, delayed write never overwrites a newer one
                self.state[i] = (version, value)

    def write(self, client: str, value: object, call: float, delays: list[float]) -> float:
        """Send `value` to all replicas; replica i applies it `delays[i]` later.
        Returns the time the write is acknowledged (the w-th fastest arrival)."""
        version = self.next_version
        self.next_version += 1
        for i, d in enumerate(delays):
            self.pending.append((call + d, i, version, value))
        ret = call + sorted(delays)[self.w - 1]
        self.history.append(Op(client, "write", value, None, call, ret))
        return ret

    def read(self, client: str, replicas: list[int], call: float, duration: float = 1.0) -> object:
        self._advance(call)
        version, value = max((self.state[i] for i in replicas), key=lambda s: s[0])
        if self.read_repair:
            for i in replicas:
                if version > self.state[i][0]:
                    self.state[i] = (version, value)
        self.history.append(Op(client, "read", None, value, call, call + duration))
        return value


def quorum_counterexample(read_repair: bool) -> QuorumRegister:
    """n = 3, w = r = 2. The write reaches replica 0 almost at once but replicas 1
    and 2 only at time 10, so it is still in flight. Reader A asks replicas {0, 1}
    and sees the new value (replica 0 has it). Reader B starts after A returned
    and asks {1, 2}, which still hold the old value."""
    reg = QuorumRegister(3, 2, 2, read_repair=read_repair)
    reg.write("writer", "new", call=0.0, delays=[1.0, 10.0, 10.0])
    reg.read("A", [0, 1], call=2.0)
    reg.read("B", [1, 2], call=4.0)
    return reg


def random_quorum_history(seed: int, read_repair: bool, n_ops: int = 7) -> list[Op]:
    """Random writes (with random per-replica delays) and reads (random replica sets)."""
    rng = _random.Random(seed)
    reg = QuorumRegister(3, 2, 2, read_repair=read_repair)
    t = 0.0
    for k in range(n_ops):
        t += rng.uniform(0.2, 2.0)
        if rng.random() < 0.35:
            reg.write(f"w{k % 2}", f"v{k}", t, [rng.uniform(0.1, 6.0) for _ in range(3)])
        else:
            reg.read(f"r{k % 3}", rng.sample(range(3), 2), t, rng.uniform(0.2, 1.5))
    return reg.history


# =========================================== a causally consistent replica

@dataclass(frozen=True)
class CausalMsg:
    sender: str
    vc: tuple[tuple[str, int], ...]      # the sender's vector clock when it sent, as sorted pairs
    text: str

    @property
    def clock(self) -> dict[str, int]:
        return dict(self.vc)


def make_conversation(seed: int, users: tuple[str, ...] = ("ana", "bo", "cy"), n_msgs: int = 9) -> list[CausalMsg]:
    """Users post messages and read each other's: a message's vector clock records
    everything its author had seen when posting."""
    rng = _random.Random(seed)
    vc = {u: {v: 0 for v in users} for u in users}
    seen = {u: set() for u in users}
    posted: list[CausalMsg] = []
    while len(posted) < n_msgs:
        u = rng.choice(users)
        unseen = [m for m in posted if m.sender != u and m not in seen[u]]
        if unseen and rng.random() < 0.5:
            m = rng.choice(unseen)
            seen[u].add(m)
            for k, x in m.clock.items():
                vc[u][k] = max(vc[u][k], x)
        else:
            vc[u][u] += 1
            posted.append(CausalMsg(u, tuple(sorted(vc[u].items())), f"{u}#{vc[u][u]}"))
    return posted


class CausalReplica:
    """Shows a message only when everything it depends on is already visible.
    `causal=False` shows messages in arrival order (no buffering)."""

    def __init__(self, causal: bool = True, users: tuple[str, ...] = ("ana", "bo", "cy")):
        self.causal = causal
        self.seen = {u: 0 for u in users}
        self.visible: list[CausalMsg] = []
        self.buffer: list[CausalMsg] = []

    def _ready(self, m: CausalMsg) -> bool:
        return all(self.seen[k] >= x - (1 if k == m.sender else 0) for k, x in m.clock.items()) and \
            self.seen[m.sender] == m.clock[m.sender] - 1

    def receive(self, m: CausalMsg) -> None:
        if not self.causal:
            self.visible.append(m)
            self.seen[m.sender] = max(self.seen[m.sender], m.clock[m.sender])
            return
        self.buffer.append(m)
        progress = True
        while progress:
            progress = False
            for b in list(self.buffer):
                if self._ready(b):
                    self.buffer.remove(b)
                    self.visible.append(b)
                    self.seen[b.sender] += 1
                    progress = True


def causal_violations(visible: list[CausalMsg], conversation: list[CausalMsg]) -> int:
    """Visible messages that appear before a message they causally depend on."""
    pos = {m.text: i for i, m in enumerate(visible)}
    bad = 0
    for m in visible:
        for other in conversation:
            if other.text != m.text and all(m.clock[k] >= x for k, x in other.clock.items()) \
                    and other.clock != m.clock and pos.get(other.text, 10**9) > pos[m.text]:
                bad += 1
    return bad


# ======================================= id generators that ignore causality

def odd_even_ids(seed: int, steps: int = 200, fast_share: float = 0.8) -> dict:
    """Two nodes hand out ids from their own counters: A odd numbers, B even.
    A is busier (it serves `fast_share` of the requests). A client does an
    operation, then a causally later one (a reply, an edit) that may be routed
    to the other node. Count the follow-ups that got a smaller id."""
    rng = _random.Random(seed)
    counters = {"A": 1, "B": 2}
    inversions, cross = 0, 0
    for _ in range(steps):
        first_node = "A" if rng.random() < fast_share else "B"
        first = counters[first_node]
        counters[first_node] += 2
        second_node = "A" if rng.random() < fast_share else "B"
        second = counters[second_node]
        counters[second_node] += 2
        cross += first_node != second_node
        inversions += second < first
    return {"cross_node": cross, "inversions": inversions, "counters": dict(counters)}
