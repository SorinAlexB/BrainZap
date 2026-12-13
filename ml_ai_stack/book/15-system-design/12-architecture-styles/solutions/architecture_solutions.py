"""Reference solutions for the chapter 15.12 exercises.

Exercise 1 (written part). A saga is not isolated: between two steps other readers
see the stock already reserved while no payment exists yet. It is also only as
reliable as its compensations; a step that cannot be undone (an email, a physical
shipment) must come last, after the "pivot" step beyond which the saga only moves forward.

Exercise 2 (written part). Serverless wins at low and bursty load because an idle
function costs nothing; an always-on instance wins once it is busy enough, because the
per-request price of serverless includes the provider's margin for idle capacity.

Exercise 3 (written part). The as-of query is replay of a prefix of the log: with an
event log "what did the registry say last Tuesday?" costs nothing extra, while a
current-state table has already overwritten the answer.

Exercise 4 (written part). Both clients read version n, both decide, the first append
succeeds and the second is refused, because the stream is at n+1. The loser re-reads,
sees the new production version, and archives it in its own events: the invariant
"at most one production version" holds without any lock.

Exercise 5 (written part). A read model added years later is built by replaying the log
from the start. Old events are upcast to the current schema when read, so the
projection code only knows one shape.
"""
from __future__ import annotations

from collections.abc import Callable

from arch_models import always_on_cost, serverless_cost
from event_sourcing import (CommandRejected, ConcurrencyError, Event, EventStore, ModelState, Projection, apply_event,
                            decide, replay)
from saga_sim import order_steps, order_world, run_saga


def saga_final_states() -> dict:
    """{fail_at: (status, final world)} for fail_at in None, 0, 1, 2."""
    out = {}
    for fail_at in (None, 0, 1, 2):
        world = order_world()
        res = run_saga(order_steps(), world, fail_at)
        out[fail_at] = (res.status, world)
    return out


def cheaper_option(requests_per_month: float, instances: int, price_per_hour: float, duration_s: float,
                   memory_gb: float, price_per_gb_second: float, price_per_million_requests: float) -> str:
    on = always_on_cost(instances, price_per_hour)
    sl = serverless_cost(requests_per_month, duration_s, memory_gb, price_per_gb_second, price_per_million_requests)
    return "serverless" if sl < on else "always_on"


def state_as_of(store: EventStore, model: str, seq: int) -> ModelState:
    """The state of a model's stream as it was after the event with global position `seq` (inclusive)."""
    state = ModelState()
    for e in store.read(model):
        if e.seq <= seq:
            apply_event(state, e)
    return state


def promote_with_retry(store: EventStore, model: str, version: int, max_attempts: int = 3,
                       between: Callable[[int], None] | None = None) -> tuple[list[Event], int]:
    """Promote to production, retrying when another writer changed the stream between our read and our append.

    `between(attempt)` is called after deciding and before appending: tests use it to inject a rival write.
    Returns (events appended, attempts used).
    """
    for attempt in range(1, max_attempts + 1):
        evs = store.read(model)
        state, v = replay(evs), len(evs)
        new = decide(state, {"type": "Promote", "model": model, "version": version, "to": "production"})
        if between:
            between(attempt)
        try:
            return (store.append(model, new, v) if new else []), attempt
        except ConcurrencyError:
            continue
    raise CommandRejected(f"gave up after {max_attempts} attempts")


class Leaderboard(Projection):
    """Read model added after the fact: best accuracy per version, across all models, from any schema of event."""
    def reset(self) -> None:
        self.accuracy: dict[tuple[str, int], float] = {}

    def apply(self, e: Event) -> None:
        if e.type == "VersionRegistered":
            self.accuracy[(e.stream, e.data["version"])] = e.data["metrics"].get("accuracy", float("nan"))

    def top(self, k: int = 3) -> list[tuple[tuple[str, int], float]]:
        return sorted(((key, a) for key, a in self.accuracy.items() if a == a), key=lambda kv: (-kv[1], kv[0]))[:k]
