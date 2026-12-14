"""Event sourcing and CQRS on a small domain: a model registry.

Write side. State is not stored; it is *derived* by replaying the events of a
stream (one stream per model name). A command is checked against that state and,
if allowed, produces new events appended with an expected stream version
(optimistic concurrency). Read side. Projections consume the global log and
maintain query-friendly views; they lag behind the log and can be rebuilt from
scratch at any time.

Invariant enforced on the write side: at most one version of a model is in
stage "production".
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

STAGES = ("staging", "production", "archived")


class ConcurrencyError(Exception):
    """The stream moved on since the command's state was read."""


class CommandRejected(Exception):
    pass


@dataclass(frozen=True)
class Event:
    seq: int                 # position in the global log
    stream: str              # model name
    version: int             # position within the stream (1-based)
    type: str
    data: dict[str, Any]
    schema: int = 2          # payload schema version


class EventStore:
    def __init__(self) -> None:
        self.log: list[Event] = []
        self.streams: dict[str, list[Event]] = {}

    def version(self, stream: str) -> int:
        return len(self.streams.get(stream, []))

    def append(self, stream: str, events: list[tuple[str, dict]], expected_version: int) -> list[Event]:
        """Append atomically if the stream is still at `expected_version`, else raise ConcurrencyError."""
        if self.version(stream) != expected_version:
            raise ConcurrencyError(f"{stream}: expected version {expected_version}, found {self.version(stream)}")
        out = []
        for i, (typ, data) in enumerate(events, start=1):
            e = Event(len(self.log), stream, expected_version + i, typ, dict(data))
            self.log.append(e)
            self.streams.setdefault(stream, []).append(e)
            out.append(e)
        return out

    def read(self, stream: str, upto: int | None = None) -> list[Event]:
        evs = self.streams.get(stream, [])
        return evs[:upto] if upto is not None else list(evs)


def upcast(e: Event) -> Event:
    """Bring an old payload to the current schema: schema 1 stored a single `accuracy`, schema 2 a `metrics` dict."""
    if e.type == "VersionRegistered" and e.schema == 1:
        return Event(e.seq, e.stream, e.version, e.type, {"version": e.data["version"], "metrics": {"accuracy": e.data["accuracy"]}}, 2)
    return e


@dataclass
class ModelState:
    stages: dict[int, str] = field(default_factory=dict)       # model version -> stage
    metrics: dict[int, dict] = field(default_factory=dict)

    def production(self) -> int | None:
        return next((v for v, s in self.stages.items() if s == "production"), None)


def apply_event(state: ModelState, e: Event) -> ModelState:
    e = upcast(e)
    if e.type == "VersionRegistered":
        state.stages[e.data["version"]] = "staging"
        state.metrics[e.data["version"]] = e.data["metrics"]
    elif e.type == "StageChanged":
        state.stages[e.data["version"]] = e.data["to"]
    else:
        raise ValueError(f"unknown event type {e.type}")
    return state


def replay(events: list[Event]) -> ModelState:
    state = ModelState()
    for e in events:
        apply_event(state, e)
    return state


class Snapshots:
    """Optional speed-up: remember (state, version) every `every` events so replay starts there."""
    def __init__(self, store: EventStore, every: int = 50):
        self.store, self.every = store, every
        self.saved: dict[str, tuple[ModelState, int]] = {}

    def load(self, stream: str) -> tuple[ModelState, int]:
        import copy
        state, v = self.saved.get(stream, (ModelState(), 0))
        state = copy.deepcopy(state)
        for e in self.store.read(stream)[v:]:
            apply_event(state, e)
        v = self.store.version(stream)
        if v - self.saved.get(stream, (None, 0))[1] >= self.every:
            self.saved[stream] = (copy.deepcopy(state), v)
        return state, v


# ----- command side -----
def decide(state: ModelState, command: dict) -> list[tuple[str, dict]]:
    """Pure decision: given the current state, which events does this command produce? Raises CommandRejected."""
    kind = command["type"]
    if kind == "Register":
        v = command["version"]
        if v in state.stages:
            raise CommandRejected(f"version {v} already registered")
        return [("VersionRegistered", {"version": v, "metrics": command.get("metrics", {})})]
    if kind == "Promote":
        v, to = command["version"], command["to"]
        if v not in state.stages:
            raise CommandRejected(f"unknown version {v}")
        if to not in STAGES:
            raise CommandRejected(f"unknown stage {to}")
        if state.stages[v] == "archived":
            raise CommandRejected("archived versions cannot be promoted")
        if state.stages[v] == to:
            return []                                           # idempotent: nothing to do
        events = []
        if to == "production" and state.production() not in (None, v):
            events.append(("StageChanged", {"version": state.production(), "to": "archived"}))
        events.append(("StageChanged", {"version": v, "to": to}))
        return events
    raise CommandRejected(f"unknown command {kind}")


def handle(store: EventStore, command: dict,
           state_loader: Callable[[str], tuple[ModelState, int]] | None = None) -> list[Event]:
    """Load the state of the command's stream, decide, and append with the version we read (optimistic concurrency)."""
    stream = command["model"]
    if state_loader:
        state, version = state_loader(stream)
    else:
        evs = store.read(stream)
        state, version = replay(evs), len(evs)
    new = decide(state, command)
    return store.append(stream, new, version) if new else []


# ----- read side -----
class Projection:
    """Base class: consume the global log from a saved position; applying an event twice is harmless."""
    def __init__(self) -> None:
        self.position = 0                       # next global seq to consume
        self.reset()

    def reset(self) -> None:
        raise NotImplementedError

    def apply(self, e: Event) -> None:
        raise NotImplementedError

    def catch_up(self, store: EventStore, limit: int | None = None) -> int:
        """Consume up to `limit` new events; returns how many were applied."""
        n = 0
        while self.position < len(store.log) and (limit is None or n < limit):
            self.apply(upcast(store.log[self.position]))
            self.position += 1
            n += 1
        return n

    def rebuild(self, store: EventStore) -> None:
        self.position = 0
        self.reset()
        self.catch_up(store)

    def lag(self, store: EventStore) -> int:
        return len(store.log) - self.position


class CurrentStages(Projection):
    """Query view: for each model name, which version is in which stage (denormalised for fast reads)."""
    def reset(self) -> None:
        self.by_model: dict[str, dict[int, str]] = {}

    def apply(self, e: Event) -> None:
        m = self.by_model.setdefault(e.stream, {})
        if e.type == "VersionRegistered":
            m[e.data["version"]] = "staging"
        elif e.type == "StageChanged":
            m[e.data["version"]] = e.data["to"]

    def stage_of(self, model: str, version: int) -> str | None:
        return self.by_model.get(model, {}).get(version)


class StageIndex(Projection):
    """Query view: stage -> set of (model, version); answers 'what is in production?' with one lookup."""
    def reset(self) -> None:
        self.index: dict[str, set[tuple[str, int]]] = {s: set() for s in STAGES}

    def apply(self, e: Event) -> None:
        if e.type == "VersionRegistered":
            self.index["staging"].add((e.stream, e.data["version"]))
        elif e.type == "StageChanged":
            key = (e.stream, e.data["version"])
            for s in STAGES:
                self.index[s].discard(key)
            self.index[e.data["to"]].add(key)


class AuditTrail(Projection):
    """Query view: human-readable history, which a current-state table cannot give."""
    def reset(self) -> None:
        self.lines: list[str] = []

    def apply(self, e: Event) -> None:
        if e.type == "VersionRegistered":
            self.lines.append(f"#{e.seq} {e.stream} v{e.data['version']} registered with {e.data['metrics']}")
        else:
            self.lines.append(f"#{e.seq} {e.stream} v{e.data['version']} -> {e.data['to']}")
