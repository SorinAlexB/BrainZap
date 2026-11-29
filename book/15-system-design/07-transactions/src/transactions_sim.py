"""A small multi-version key-value store with selectable isolation levels, and a
scheduler that runs transactions in every possible interleaving, from chapter
15.7. Time is explicit: a transaction is a generator that yields between
operations, and a schedule says whose turn comes next. That makes every
anomaly reproducible and lets us check all interleavings, not one lucky run."""
from __future__ import annotations

import itertools
from collections.abc import Callable, Generator, Iterator
from dataclasses import dataclass, field
from typing import Any

LEVELS = ["read_uncommitted", "read_committed", "repeatable_read", "snapshot", "serializable"]


class TransactionAborted(Exception):
    """The database ended the transaction; its writes are gone."""


class WouldBlock(TransactionAborted):
    """A write lock is held by another unfinished transaction. A real database
    would make this transaction wait; here the attempt is reported as blocked."""


class SerializationFailure(TransactionAborted):
    """Committing (or writing) would break the isolation level's guarantee."""


@dataclass
class _Version:
    key: str
    value: Any            # None marks a deletion
    creator: int


class Database:
    """Versions of every key, kept in creation order (multi-version
    concurrency control, MVCC).

    isolation:
      read_uncommitted  reads see every version, even from unfinished transactions
      read_committed    reads see the newest committed version at the time of each read
      repeatable_read   reads see the versions committed before the transaction began, as in
                        InnoDB: no first-committer-wins, so lost updates are possible
      snapshot          snapshot isolation as defined by Berenson et al. (1995): repeatable_read
                        plus first-committer-wins: a write to a key that was changed after the
                        snapshot fails (this detects lost updates)
      serializable      snapshot plus a check at commit that everything the
                        transaction read is unchanged (optimistic, serial-equivalent)
    prevent_dirty_writes: a write to a key another unfinished transaction has written
    is refused (blocked). Turn it off only to demonstrate dirty writes.
    """

    def __init__(self, isolation: str, initial: dict[str, Any] | None = None, prevent_dirty_writes: bool = True) -> None:
        if isolation not in LEVELS:
            raise ValueError(f"isolation must be one of {LEVELS}")
        self.isolation = isolation
        self.prevent_dirty_writes = prevent_dirty_writes
        self.versions: dict[str, list[_Version]] = {}
        self.committed: set[int] = {0}
        self.active: set[int] = set()
        self._next_id = 1
        for k, v in (initial or {}).items():
            self.versions.setdefault(k, []).append(_Version(k, v, 0))

    def begin(self) -> "Transaction":
        t = Transaction(self, self._next_id, frozenset(self.committed))
        self._next_id += 1
        self.active.add(t.id)
        return t

    def committed_value(self, key: str, exclude: int | None = None) -> Any:
        """Newest committed value of a key (optionally ignoring one transaction)."""
        for v in reversed(self.versions.get(key, [])):
            if v.creator in self.committed and v.creator != exclude:
                return v.value
        return None

    def committed_state(self) -> dict[str, Any]:
        """Latest committed value of every key that is not deleted."""
        state = {k: self.committed_value(k) for k in self.versions}
        return {k: v for k, v in state.items() if v is not None}


class Transaction:
    def __init__(self, db: Database, tid: int, snapshot: frozenset[int]) -> None:
        self.db, self.id, self.snapshot = db, tid, snapshot
        self.status = "active"
        self.writes: set[str] = set()
        self._reads: list[tuple[Callable[[Database], Any], Any]] = []    # (re-evaluation, observed result)

    # ----------------------------------------------------------- visibility
    def _visible(self, v: _Version, ignore_own: bool = False) -> bool:
        if v.creator == self.id:
            return not ignore_own
        level = self.db.isolation
        if level == "read_uncommitted":
            return True
        if level == "read_committed":
            return v.creator in self.db.committed
        return v.creator in self.snapshot

    def _value_of(self, key: str, ignore_own: bool = False) -> Any:
        for v in reversed(self.db.versions.get(key, [])):
            if self._visible(v, ignore_own):
                return v.value
        return None

    def _check_active(self) -> None:
        if self.status != "active":
            raise TransactionAborted(f"transaction {self.id} is {self.status}")

    # ---------------------------------------------------------------- reads
    def read(self, key: str) -> Any:
        """Value of a key as this transaction sees it (None if absent)."""
        self._check_active()
        if self.db.isolation == "serializable":
            self._reads.append((lambda db, k=key: db.committed_value(k, exclude=self.id), self._value_of(key, ignore_own=True)))
        return self._value_of(key)

    def select(self, predicate: Callable[[str, Any], bool]) -> dict[str, Any]:
        """All (key, value) pairs this transaction sees that satisfy the predicate."""
        self._check_active()
        if self.db.isolation == "serializable":
            observed = self._matching(predicate, ignore_own=True)
            self._reads.append((lambda db: {k: v for k in db.versions if (v := db.committed_value(k, exclude=self.id)) is not None
                                            and predicate(k, v)}, observed))
        return self._matching(predicate)

    def _matching(self, predicate: Callable[[str, Any], bool], ignore_own: bool = False) -> dict[str, Any]:
        out = {}
        for k in self.db.versions:
            v = self._value_of(k, ignore_own)
            if v is not None and predicate(k, v):
                out[k] = v
        return out

    # --------------------------------------------------------------- writes
    def write(self, key: str, value: Any) -> None:
        self._write(key, value, check_snapshot=True)

    def delete(self, key: str) -> None:
        self._write(key, None, check_snapshot=True)

    def update(self, key: str, fn: Callable[[Any], Any]) -> Any:
        """Atomic read-modify-write on the newest committed value, like
        `UPDATE t SET x = x + 1`. The write lock is taken before the value is read."""
        self._check_active()
        self._lock(key)
        base = None
        for v in reversed(self.db.versions.get(key, [])):
            if v.creator == self.id or v.creator in self.db.committed:
                base = v.value
                break
        new = fn(base)
        self._write(key, new, check_snapshot=False)
        return new

    def _lock(self, key: str) -> None:
        if self.db.prevent_dirty_writes:
            for v in self.db.versions.get(key, []):
                if v.creator != self.id and v.creator in self.db.active:
                    raise WouldBlock(f"key {key!r} is being written by transaction {v.creator}")

    def _write(self, key: str, value: Any, check_snapshot: bool) -> None:
        self._check_active()
        self._lock(key)
        if check_snapshot and self.db.isolation in ("snapshot", "serializable"):
            for v in self.db.versions.get(key, []):
                if v.creator in self.db.committed and v.creator not in self.snapshot:
                    self._abort_with("SerializationFailure", f"key {key!r} was changed after this transaction's snapshot")
        self.db.versions.setdefault(key, []).append(_Version(key, value, self.id))
        self.writes.add(key)

    # ----------------------------------------------------------- finishing
    def commit(self) -> None:
        self._check_active()
        if self.db.isolation == "serializable":
            for reevaluate, observed in self._reads:
                if reevaluate(self.db) != observed:
                    self._abort_with("SerializationFailure", "something this transaction read has changed")
        self.db.active.discard(self.id)
        self.db.committed.add(self.id)
        self.status = "committed"

    def abort(self) -> None:
        if self.status != "active":
            return
        for versions in self.db.versions.values():
            versions[:] = [v for v in versions if v.creator != self.id]
        self.db.active.discard(self.id)
        self.status = "aborted"

    def _abort_with(self, kind: str, message: str) -> None:
        self.abort()
        raise SerializationFailure(message) if kind == "SerializationFailure" else TransactionAborted(message)


# ------------------------------------------------------------- scheduling

Program = Callable[[Transaction, dict], Generator[None, None, None]]


@dataclass
class RunResult:
    state: dict[str, Any]
    outcomes: list[str]                      # committed, aborted or blocked, per program
    seen: list[dict] = field(default_factory=list)   # what each program recorded


def run_schedule(isolation: str, initial: dict[str, Any], programs: list[Program], schedule: list[int],
                 prevent_dirty_writes: bool = True) -> RunResult:
    """Run each program (a generator taking `(txn, seen)`) one step at a time in the
    order given by `schedule` (a list of program indexes). A program that is
    aborted or blocked stops; a finished program ignores further turns. Programs
    that never commit by the end of the schedule are aborted."""
    db = Database(isolation, initial, prevent_dirty_writes)
    txns: list[Transaction | None] = [None] * len(programs)
    gens: list[Any] = [None] * len(programs)
    seen: list[dict] = [{} for _ in programs]
    outcomes = ["unfinished"] * len(programs)
    for i in schedule:
        if outcomes[i] != "unfinished":
            continue
        if txns[i] is None:                   # a transaction begins (takes its snapshot) at its first turn
            txns[i] = db.begin()
            gens[i] = programs[i](txns[i], seen[i])
        try:
            next(gens[i])
        except StopIteration:
            outcomes[i] = txns[i].status if txns[i].status != "active" else "aborted"
        except WouldBlock:
            outcomes[i] = "blocked"
        except TransactionAborted:
            outcomes[i] = "aborted"
    for i, t in enumerate(txns):
        if outcomes[i] == "unfinished":
            if t is None:
                outcomes[i] = "not run"
            else:
                t.abort()                     # no effect if it already committed
                outcomes[i] = t.status
    return RunResult(db.committed_state(), outcomes, seen)


def all_schedules(step_counts: list[int]) -> Iterator[list[int]]:
    """Every interleaving of programs with the given numbers of steps
    (each program's own steps stay in order)."""
    n = sum(step_counts)

    def rec(remaining: list[int], prefix: list[int]) -> Iterator[list[int]]:
        if len(prefix) == n:
            yield list(prefix)
            return
        for i, r in enumerate(remaining):
            if r:
                remaining[i] -= 1
                prefix.append(i)
                yield from rec(remaining, prefix)
                prefix.pop()
                remaining[i] += 1

    yield from rec(list(step_counts), [])


def serial_states(isolation: str, initial: dict[str, Any], programs: list[Program], subset: list[int]) -> list[dict[str, Any]]:
    """Final states of running the programs in `subset` one after another, in
    every order. These are the only outcomes a serializable run may produce."""
    states = []
    for order in itertools.permutations(subset):
        schedule = [i for i in order for _ in range(20)]
        states.append(run_schedule(isolation, initial, programs, schedule).state)
    return states


# ---------------------------------------------------------------- scenarios

@dataclass
class Scenario:
    name: str
    initial: dict[str, Any]
    programs: list[Program]
    steps: list[int]
    is_anomaly: Callable[[RunResult], bool]
    description: str = ""


def _dirty_read() -> Scenario:
    def writer(t, seen):
        t.write("x", 99)
        yield
        t.abort()
        yield

    def reader(t, seen):
        seen["x"] = t.read("x")
        yield
        t.commit()

    return Scenario("dirty read", {"x": 1}, [writer, reader], [3, 2], lambda r: r.seen[1].get("x") == 99,
                    "a reader sees a write that is later rolled back")


def dirty_write_scenario() -> Scenario:
    """Not in `scenarios()`: it only shows up when dirty-write protection is switched off."""
    def buyer(me):
        def prog(t, seen):
            t.write("listing_owner", me)
            yield
            t.write("invoice_to", me)
            yield
            t.commit()
        return prog

    return Scenario("dirty write", {"listing_owner": "-", "invoice_to": "-"}, [buyer("alice"), buyer("bob")], [3, 3],
                    lambda r: r.state["listing_owner"] != r.state["invoice_to"],
                    "two buyers of one car interleave: the listing goes to one, the invoice to the other")


def _read_skew() -> Scenario:
    def transfer(t, seen):
        t.write("a", 400)
        yield
        t.write("b", 600)
        yield
        t.commit()

    def audit(t, seen):
        seen["a"] = t.read("a")
        yield
        seen["b"] = t.read("b")
        yield
        t.commit()

    return Scenario("read skew", {"a": 500, "b": 500}, [transfer, audit], [3, 3],
                    lambda r: "a" in r.seen[1] and "b" in r.seen[1] and r.seen[1]["a"] + r.seen[1]["b"] != 1000,
                    "an audit reads two accounts while a transfer moves 100 between them")


def _lost_update() -> Scenario:
    def incr(t, seen):
        v = t.read("x")
        yield
        t.write("x", v + 1)
        yield
        t.commit()

    return Scenario("lost update", {"x": 0}, [incr, incr], [3, 3],
                    lambda r: r.outcomes == ["committed", "committed"] and r.state["x"] != 2,
                    "two read-modify-write increments of a counter both commit but x is not 2")


def _atomic_update() -> Scenario:
    def incr(t, seen):
        t.update("x", lambda v: v + 1)
        yield
        t.commit()

    return Scenario("lost update, atomic UPDATE", {"x": 0}, [incr, incr], [2, 2],
                    lambda r: r.outcomes.count("committed") != r.state["x"],
                    "the same increments done as one atomic update; anomaly if x differs from the number of commits")


def _write_skew() -> Scenario:
    def go_off_call(me):
        def prog(t, seen):
            n = len(t.select(lambda k, v: v == "on"))
            yield
            if n >= 2:
                t.write(me, "off")
            yield
            t.commit()
        return prog

    return Scenario("write skew", {"alice": "on", "bob": "on"}, [go_off_call("alice"), go_off_call("bob")], [3, 3],
                    lambda r: sum(v == "on" for v in r.state.values()) == 0,
                    "two doctors each go off call after checking that two are on call; nobody is left")


def _phantom() -> Scenario:
    def book(me):
        def prog(t, seen):
            taken = t.select(lambda k, v: v["room"] == "A" and v["slot"] == 9)
            yield
            if not taken:
                t.write(f"booking_{me}", {"room": "A", "slot": 9, "who": me})
            yield
            t.commit()
        return prog

    return Scenario("phantom (double booking)", {}, [book("alice"), book("bob")], [3, 3],
                    lambda r: sum(v["room"] == "A" and v["slot"] == 9 for v in r.state.values()) > 1,
                    "two people check that a room is free at 9:00 and both book it")


def scenarios() -> list[Scenario]:
    return [_dirty_read(), _read_skew(), _lost_update(), _atomic_update(), _write_skew(), _phantom()]


def anomaly_table(levels: list[str] | None = None, scenario_list: list[Scenario] | None = None) -> dict[str, dict[str, tuple[int, int]]]:
    """For each scenario and level: (interleavings with the anomaly, interleavings in total)."""
    table: dict[str, dict[str, tuple[int, int]]] = {}
    for sc in scenario_list or scenarios():
        table[sc.name] = {}
        schedules = list(all_schedules(sc.steps))
        for level in levels or LEVELS:
            bad = sum(sc.is_anomaly(run_schedule(level, sc.initial, sc.programs, s)) for s in schedules)
            table[sc.name][level] = (bad, len(schedules))
    return table


# -------------------------------------------------------- cost of isolation

def abort_rate(isolation: str, n_clients: int, n_keys: int, trials: int, seed: int = 0, reads: int = 2) -> float:
    """Fraction of transactions that do not commit when `n_clients` run at once.
    Each reads `reads` random keys, then writes one random key, with their steps
    interleaved at random. 'Blocked' transactions count as not committed."""
    import random
    rng = random.Random(seed)
    initial = {f"k{i}": 0 for i in range(n_keys)}
    lost = 0
    for _ in range(trials):
        plans = [([f"k{rng.randrange(n_keys)}" for _ in range(reads)], f"k{rng.randrange(n_keys)}") for _ in range(n_clients)]

        def make(plan):
            read_keys, write_key = plan

            def prog(t, seen):
                total = 0
                for k in read_keys:
                    total += t.read(k) or 0
                    yield
                t.write(write_key, total + 1)
                yield
                t.commit()
            return prog

        steps = reads + 2
        schedule = [i for i in range(n_clients) for _ in range(steps)]
        rng.shuffle(schedule)
        result = run_schedule(isolation, initial, [make(p) for p in plans], schedule)
        lost += n_clients - result.outcomes.count("committed")
    return lost / (trials * n_clients)
