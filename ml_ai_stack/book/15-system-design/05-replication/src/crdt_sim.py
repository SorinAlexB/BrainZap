"""State-based CRDTs from chapter 15.5: a grow-only counter, a counter that
also decrements, an observed-remove set, and for contrast a last-write-wins
set and register. Every `merge` is a join: it is commutative, associative
and idempotent, so replicas that have seen the same updates hold equal state
whatever order they merged in."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class GCounter:
    """Grow-only counter: one slot per replica; a replica only raises its own slot."""
    slots: dict[str, int] = field(default_factory=dict)

    def inc(self, replica: str, n: int = 1) -> None:
        if n < 0:
            raise ValueError("a G-Counter cannot decrease")
        self.slots[replica] = self.slots.get(replica, 0) + n

    @property
    def value(self) -> int:
        return sum(self.slots.values())

    def merge(self, other: "GCounter") -> "GCounter":
        keys = sorted(self.slots.keys() | other.slots.keys())     # sorted: stable printing across runs
        return GCounter({k: max(self.slots.get(k, 0), other.slots.get(k, 0)) for k in keys})


@dataclass
class PNCounter:
    """Two G-Counters, one for increments and one for decrements."""
    pos: GCounter = field(default_factory=GCounter)
    neg: GCounter = field(default_factory=GCounter)

    def add(self, replica: str, n: int) -> None:
        (self.pos if n >= 0 else self.neg).inc(replica, abs(n))

    @property
    def value(self) -> int:
        return self.pos.value - self.neg.value

    def merge(self, other: "PNCounter") -> "PNCounter":
        return PNCounter(self.pos.merge(other.pos), self.neg.merge(other.neg))


@dataclass
class ORSet:
    """Observed-remove set. Every add creates a unique tag (replica, counter).
    A remove deletes only the tags it has *observed*; an add it has not seen
    carries a tag nobody removed, so it survives (add wins over a concurrent remove)."""
    adds: dict[object, set] = field(default_factory=dict)      # element -> tags
    removed: set = field(default_factory=set)                  # tags of removed adds
    clock: dict[str, int] = field(default_factory=dict)

    def add(self, replica: str, element) -> None:
        self.clock[replica] = self.clock.get(replica, 0) + 1
        self.adds.setdefault(element, set()).add((replica, self.clock[replica]))

    def remove(self, element) -> None:
        self.removed |= self.adds.get(element, set())

    @property
    def elements(self) -> set:
        return {e for e, tags in self.adds.items() if tags - self.removed}

    def merge(self, other: "ORSet") -> "ORSet":
        adds = {e: self.adds.get(e, set()) | other.adds.get(e, set()) for e in self.adds.keys() | other.adds.keys()}
        clock = {r: max(self.clock.get(r, 0), other.clock.get(r, 0)) for r in self.clock.keys() | other.clock.keys()}
        return ORSet(adds, self.removed | other.removed, clock)

    def state(self):
        """A comparable snapshot of the whole state (not just the visible elements)."""
        return ({e: frozenset(t) for e, t in self.adds.items() if t}, frozenset(self.removed))


@dataclass
class LWWSet:
    """Last-write-wins element set: each add or remove carries a timestamp and
    the larger timestamp decides, ties going to the remove. A concurrent add
    can lose to a remove whose clock is ahead."""
    add_ts: dict[object, float] = field(default_factory=dict)
    rem_ts: dict[object, float] = field(default_factory=dict)

    def add(self, element, ts: float) -> None:
        self.add_ts[element] = max(ts, self.add_ts.get(element, float("-inf")))

    def remove(self, element, ts: float) -> None:
        self.rem_ts[element] = max(ts, self.rem_ts.get(element, float("-inf")))

    @property
    def elements(self) -> set:
        return {e for e, a in self.add_ts.items() if a > self.rem_ts.get(e, float("-inf"))}

    def merge(self, other: "LWWSet") -> "LWWSet":
        def join(x, y):
            return {k: max(x.get(k, float("-inf")), y.get(k, float("-inf"))) for k in x.keys() | y.keys()}
        return LWWSet(join(self.add_ts, other.add_ts), join(self.rem_ts, other.rem_ts))


@dataclass
class LWWRegister:
    """One value with a (timestamp, replica id) stamp; merge keeps the larger stamp."""
    value: object = None
    stamp: tuple = (float("-inf"), "")

    def set(self, value, ts: float, replica: str) -> None:
        if (ts, replica) > self.stamp:
            self.value, self.stamp = value, (ts, replica)

    def merge(self, other: "LWWRegister") -> "LWWRegister":
        return LWWRegister(self.value, self.stamp) if self.stamp >= other.stamp else LWWRegister(other.value, other.stamp)


# ------------------------------------------------ random runs and law checks
import random as _random

KINDS = ("gcounter", "pncounter", "orset", "lwwset")


def _new(kind: str):
    return {"gcounter": GCounter, "pncounter": PNCounter, "orset": ORSet, "lwwset": LWWSet}[kind]()


def _local_op(kind: str, rep, name: str, rng: _random.Random, clock: list[int]) -> None:
    clock[0] += 1
    if kind == "gcounter":
        rep.inc(name, rng.randint(1, 5))
    elif kind == "pncounter":
        rep.add(name, rng.randint(-5, 5))
    elif kind == "orset":
        (rep.add(name, rng.choice("abc")) if rng.random() < 0.6 else rep.remove(rng.choice("abc")))
    else:
        # each replica's clock is a global tick plus a fixed skew, so timestamps differ across replicas
        ts = clock[0] + {"A": 0.0, "B": 0.3, "C": -0.4}[name]
        (rep.add(rng.choice("abc"), ts) if rng.random() < 0.6 else rep.remove(rng.choice("abc"), ts))


def random_run(kind: str, seed: int, steps: int = 60, names: tuple[str, ...] = ("A", "B", "C")) -> dict:
    """Replicas apply random local updates, and now and then one replica merges
    another's state (a gossip message). Returns each replica's state at the end."""
    rng = _random.Random(seed)
    reps = {n: _new(kind) for n in names}
    clock = [0]
    for _ in range(steps):
        if rng.random() < 0.7:
            n = rng.choice(names)
            _local_op(kind, reps[n], n, rng, clock)
        else:
            a, b = rng.sample(names, 2)
            reps[a] = reps[a].merge(reps[b])
    return reps


def merge_all(states: list, rng: _random.Random):
    """Fold the states together in a random order."""
    order = states[:]
    rng.shuffle(order)
    out = order[0]
    for s in order[1:]:
        out = out.merge(s)
    return out


def check_laws(kind: str, trials: int, seed: int = 0) -> dict[str, int]:
    """Count the trials in which merge is commutative, associative and
    idempotent, and in which full gossip in different random orders gives the
    same state on every replica."""
    ok = {"commutative": 0, "associative": 0, "idempotent": 0, "converges": 0}
    for t in range(trials):
        reps = random_run(kind, seed * 10_000 + t)
        a, b, c = reps["A"], reps["B"], reps["C"]
        ok["commutative"] += a.merge(b) == b.merge(a)
        ok["associative"] += a.merge(b).merge(c) == a.merge(b.merge(c))
        ok["idempotent"] += a.merge(a) == a
        rng = _random.Random(t)
        finals = [merge_all([a, b, c], rng) for _ in range(5)]
        ok["converges"] += all(f == finals[0] for f in finals)
    return ok
