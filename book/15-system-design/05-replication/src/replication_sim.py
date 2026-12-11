"""Leader-follower replication lag, session guarantees, failover loss, quorums,
read repair, version-number siblings and version vectors, from chapter 15.5."""
from __future__ import annotations

import bisect
import itertools
import math
from dataclasses import dataclass, field

import numpy as np

LEADER = -1


# ------------------------------------------------- single-leader replication

@dataclass
class LeaderFollower:
    """One leader and several asynchronous followers.

    Every write is appended to the leader's replication log at its commit
    time. Follower i applies an entry `lags[i]` seconds after it was committed
    (a constant lag per follower keeps the model simple). Positions in the log
    ("offsets") start at 1."""
    lags: list[float]
    times: list[float] = field(default_factory=list)
    entries: list[tuple[str, object]] = field(default_factory=list)
    by_key: dict[str, list[int]] = field(default_factory=dict)  # key -> offsets that wrote it

    def write(self, t: float, key: str, value: object) -> int:
        """Commit a write on the leader at time t; return its log offset."""
        if self.times and t < self.times[-1]:
            raise ValueError("writes must be appended in time order")
        self.times.append(t)
        self.entries.append((key, value))
        self.by_key.setdefault(key, []).append(len(self.entries))
        return len(self.entries)

    def applied_offset(self, replica: int, t: float) -> int:
        """How many log entries `replica` has applied by time t."""
        lag = 0.0 if replica == LEADER else self.lags[replica]
        return bisect.bisect_right(self.times, t - lag)

    def read(self, replica: int, t: float, key: str) -> object:
        """Latest value of key visible on `replica` at time t (None if absent)."""
        offs = self.by_key.get(key, [])
        j = bisect.bisect_right(offs, self.applied_offset(replica, t))
        return self.entries[offs[j - 1] - 1][1] if j else None


def run_sessions(cluster: LeaderFollower, n_users: int, strategy: str,
                 rng: np.random.Generator, mean_gap: float = 0.5) -> dict[str, float]:
    """Each user updates their profile, then reads it back twice.

    Strategies for choosing the replica of each read:
      "random"     any follower, uniformly at random
      "sticky"     always the same follower, chosen by hashing the user id
      "leader"     always the leader
      "min_offset" the client remembers the offset of its own last write and
                   uses a random follower that has applied it, else the leader

    Counts violations of read-your-writes (a read misses the user's own write)
    and of monotonic reads (the second read is older than the first)."""
    k = len(cluster.lags)
    t_write = np.sort(rng.uniform(0, n_users * 0.1, size=n_users))
    offsets = [cluster.write(float(t), f"user{u}", f"profile-v2-{u}") for u, t in enumerate(t_write)]
    ryw = mono = leader_reads = 0
    for u, t in enumerate(t_write):
        t1 = t + rng.exponential(mean_gap)
        t2 = t1 + rng.exponential(mean_gap)
        seen = []
        for tr in (t1, t2):
            if strategy == "random":
                rep = int(rng.integers(k))
            elif strategy == "sticky":
                rep = u % k
            elif strategy == "leader":
                rep = LEADER
            elif strategy == "min_offset":
                ok = [i for i in range(k) if cluster.applied_offset(i, tr) >= offsets[u]]
                rep = int(rng.choice(ok)) if ok else LEADER
            else:
                raise ValueError(f"unknown strategy {strategy}")
            leader_reads += rep == LEADER
            seen.append(cluster.read(rep, tr, f"user{u}") is not None)
        ryw += (not seen[0]) + (not seen[1])
        mono += seen[0] and not seen[1]
    reads = 2 * n_users
    return {"ryw_violation_rate": ryw / reads, "monotonic_violation_rate": mono / n_users,
            "leader_read_share": leader_reads / reads}


def failover_loss(cluster: LeaderFollower, t_crash: float, promoted: int) -> int:
    """Writes committed on the old leader by t_crash that the promoted follower
    had not applied: they are lost when that follower becomes the new leader."""
    return cluster.applied_offset(LEADER, t_crash) - cluster.applied_offset(promoted, t_crash)


# ------------------------------------------------------------------- quorums

def quorums_always_overlap(n: int, w: int, r: int) -> bool:
    """Exhaustively check that every set of w replicas shares at least one
    replica with every set of r replicas."""
    nodes = range(n)
    return all(set(W) & set(R) for W in itertools.combinations(nodes, w)
               for R in itertools.combinations(nodes, r))


def stale_read_probability(n: int, w: int, r: int) -> float:
    """P(a read of r random replicas misses all w replicas that have the latest
    write), with both sets chosen uniformly at random: C(n-w, r) / C(n, r)."""
    return math.comb(n - w, r) / math.comb(n, r)


class LeaderlessStore:
    """Dynamo-style store with n replicas. Each replica maps key -> (version, value).

    A write reaches only the replicas in `reached` (the others are down or
    slow) and succeeds if at least w acknowledge. A read asks r replicas,
    returns the value with the highest version, and repairs any contacted
    replica that returned an older version (read repair)."""

    def __init__(self, n: int, w: int, r: int):
        self.n, self.w, self.r = n, w, r
        self.replicas: list[dict[str, tuple[int, object]]] = [{} for _ in range(n)]
        self.clock = 0

    def write(self, key: str, value: object, reached: list[int]) -> bool:
        if len(reached) < self.w:
            return False
        self.clock += 1
        for i in reached:
            self.replicas[i][key] = (self.clock, value)
        return True

    def read(self, key: str, asked: list[int], repair: bool = True) -> object:
        if len(asked) < self.r:
            raise ValueError("not enough replicas for a read quorum")
        answers = [(self.replicas[i].get(key, (0, None)), i) for i in asked]
        (version, value), _ = max(answers, key=lambda a: a[0][0])
        if repair:
            for (v, _), i in answers:
                if v < version:
                    self.replicas[i][key] = (version, value)
        return value

    def anti_entropy(self) -> int:
        """Background sync: bring every replica up to the newest version of each
        key. Returns how many (replica, key) copies were fixed."""
        fixed = 0
        keys = set().union(*self.replicas)
        for key in keys:
            best = max((rep.get(key, (0, None)) for rep in self.replicas), key=lambda x: x[0])
            for rep in self.replicas:
                if rep.get(key, (0, None))[0] < best[0]:
                    rep[key] = best
                    fixed += 1
        return fixed

    def stale_copies(self, key: str) -> int:
        newest = max(rep.get(key, (0, None))[0] for rep in self.replicas)
        return sum(rep.get(key, (0, None))[0] < newest for rep in self.replicas)


# --------------------------------------------------- detecting concurrency

class VersionedKeyStore:
    """DDIA's single-replica algorithm for detecting concurrent writes.

    The server keeps a version counter per key. A client must send the version
    it last read; the server overwrites every value with that version or lower
    (the client has merged them) and keeps newer ones as siblings (they are
    concurrent with this write)."""

    def __init__(self):
        self.version: dict[str, int] = {}
        self.values: dict[str, list[tuple[int, object]]] = {}

    def read(self, key: str) -> tuple[list[object], int]:
        return [v for _, v in self.values.get(key, [])], self.version.get(key, 0)

    def write(self, key: str, value: object, seen_version: int) -> tuple[list[object], int]:
        new = self.version.get(key, 0) + 1
        self.version[key] = new
        kept = [(ver, v) for ver, v in self.values.get(key, []) if ver > seen_version]
        self.values[key] = kept + [(new, value)]
        return self.read(key)


def vv_compare(a: dict[str, int], b: dict[str, int]) -> str:
    """Compare two version vectors: "equal", "before" (a happened before b),
    "after", or "concurrent". Missing entries count as 0."""
    ids = set(a) | set(b)
    le = all(a.get(i, 0) <= b.get(i, 0) for i in ids)
    ge = all(a.get(i, 0) >= b.get(i, 0) for i in ids)
    if le and ge:
        return "equal"
    if le:
        return "before"
    if ge:
        return "after"
    return "concurrent"


def vv_merge(a: dict[str, int], b: dict[str, int]) -> dict[str, int]:
    """Elementwise maximum: the smallest vector that dominates both."""
    return {i: max(a.get(i, 0), b.get(i, 0)) for i in set(a) | set(b)}


def lww(writes: list[tuple[float, object]]) -> object:
    """Last write wins: keep the value with the largest timestamp, drop the rest."""
    return max(writes, key=lambda tw: tw[0])[1]


# ------------------------------------------------------ multi-leader conflicts

class MultiLeaderRegister:
    """Several leaders each accept writes to one register and later exchange them.

    Each leader keeps every write it has seen as (timestamp, leader id, write
    id, value). `sync()` is all-to-all: afterwards every leader has every
    write. Two conflict policies turn that set into a value: last write wins
    (keep one, silently drop the rest) or keep every concurrent value for the
    application to merge (here: the union of the list items written)."""

    def __init__(self, n_leaders: int):
        self.seen: list[dict[int, tuple[float, int, object]]] = [{} for _ in range(n_leaders)]
        self.next_id = 0

    def write(self, leader: int, t: float, value: object) -> None:
        self.seen[leader][self.next_id] = (t, leader, value)
        self.next_id += 1

    def sync(self) -> None:
        merged: dict[int, tuple[float, int, object]] = {}
        for s in self.seen:
            merged.update(s)
        self.seen = [dict(merged) for _ in self.seen]

    def value_lww(self, leader: int) -> object:
        """Highest (timestamp, leader id) wins; the leader id breaks ties."""
        return max(self.seen[leader].values(), key=lambda x: (x[0], x[1]))[2]

    def value_union(self, leader: int) -> list[object]:
        """Keep every written item (values are lists of items): no write lost."""
        return sorted({item for _, _, v in self.seen[leader].values() for item in v})


# ----------------------------------------------------- consistent prefix reads

def prefix_violations(lag_question: float, lag_answer: float, n_pairs: int,
                      rng: np.random.Generator, gap: float = 0.1) -> float:
    """Fraction of reader snapshots that show an answer without its question.

    A question is written at time t and its answer at t + gap. Question and
    answer live on two partitions whose replicas lag by `lag_question` and
    `lag_answer` seconds. A reader looks at a random time; it sees a write once
    that write's replica has applied it. Making both lags equal models storing
    causally related writes in one partition (one replication order)."""
    bad = 0
    for _ in range(n_pairs):
        t = rng.uniform(0, 10)
        look = rng.uniform(t, t + 3)
        saw_q = look >= t + lag_question
        saw_a = look >= t + gap + lag_answer
        bad += saw_a and not saw_q
    return bad / n_pairs
