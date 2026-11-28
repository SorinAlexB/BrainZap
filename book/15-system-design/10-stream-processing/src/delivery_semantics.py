"""At-most-once, at-least-once and exactly-once *effects*, under random crashes.

One consumer reads a single-partition log of keyed events and counts events per
key into a durable store, while also sending one message per event to a sink.
A crash can strike before any step. After a crash the consumer restarts from
its last committed offset; the store and the sink survive. The strategies differ
only in the order of the steps and in what is stored together.

* "at_most_once":  commit the offset, then process. A crash in between loses events.
* "at_least_once": process, then commit. A crash in between reprocesses events.
* "idempotent":    store the offset of the last applied event in the same atomic
                   write as the count, and skip events at or below it; the sink
                   write is an upsert keyed by offset.
* "checkpoint":    keep state in memory, snapshot state and offset together
                   every few events; after a crash restore the snapshot and replay.
                   State is exactly right, but sink messages sent since the last
                   snapshot are sent again.
"""
from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field

STRATEGIES = ("at_most_once", "at_least_once", "idempotent", "checkpoint")


class Crash(Exception):
    pass


@dataclass
class Outcome:
    counts: Counter
    sink_messages: int                 # messages the sink received, duplicates included
    sink_distinct: int                 # distinct events the sink holds
    crashes: int
    state_correct: bool = False
    missing: int = 0                   # events never counted
    extra: int = 0                     # counted more than once
    log: list[str] = field(default_factory=list)


def run_consumer(keys: list[str], strategy: str, crash_rate: float = 0.05, seed: int = 0, batch: int = 4,
                 checkpoint_every: int = 6) -> Outcome:
    """Process the events (their keys, offsets 0..n-1) with a given strategy and random crashes."""
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}")
    rng = random.Random(seed)
    n = len(keys)
    store: Counter = Counter()          # durable: key -> count
    applied = -1                        # durable: offset of the last applied event ("idempotent")
    committed = 0                       # durable: next offset to read
    sink: list[int] = []                # durable: offsets of events the sink received
    snapshot = (Counter(), 0)           # durable: (state, offset) of the last checkpoint
    crashes = 0

    def step() -> None:                 # every durable action can be preceded by a crash
        if rng.random() < crash_rate:
            raise Crash

    while committed < n if strategy != "checkpoint" else snapshot[1] < n:
        try:
            if strategy == "checkpoint":
                state, pos = Counter(snapshot[0]), snapshot[1]
                since = 0
                while pos < n:
                    step()
                    state[keys[pos]] += 1
                    step()
                    sink.append(pos)
                    pos += 1
                    since += 1
                    if since == checkpoint_every or pos == n:
                        step()
                        snapshot = (Counter(state), pos)      # state and offset saved together
                        since = 0
                store = state
                break
            start = committed
            offsets = list(range(start, min(start + batch, n)))
            if strategy == "at_most_once":
                step()
                committed = offsets[-1] + 1
            for off in offsets:
                step()
                if strategy == "idempotent":
                    if off > applied:
                        store[keys[off]] += 1
                        applied = off                          # one atomic write: count and offset
                    step()
                    if off not in sink:
                        sink.append(off)                       # upsert by offset: idempotent
                else:
                    store[keys[off]] += 1
                    step()
                    sink.append(off)
            if strategy != "at_most_once":
                step()
                committed = offsets[-1] + 1
        except Crash:
            crashes += 1
    truth = Counter(keys)
    diff_missing = sum(max(0, truth[k] - store[k]) for k in truth)
    diff_extra = sum(max(0, store[k] - truth[k]) for k in store)
    return Outcome(store, len(sink), len(set(sink)), crashes, store == truth, diff_missing, diff_extra)
