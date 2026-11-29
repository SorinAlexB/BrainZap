"""A saga: a sequence of local transactions with compensating actions instead of one distributed transaction.

Each step does its own local commit. If step i fails, the compensations of steps
i-1 ... 0 are run in reverse order. Compensation is a *semantic* undo (release the
stock, refund the card), not a rollback: other transactions may have seen the
intermediate state, and a step such as "email sent" cannot be undone.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field


class StepFailed(Exception):
    pass


@dataclass
class Step:
    name: str
    action: Callable[[dict], None]
    compensate: Callable[[dict], None]


@dataclass
class SagaResult:
    status: str                                   # "completed" or "compensated"
    trace: list[str] = field(default_factory=list)
    visible_states: list[dict] = field(default_factory=list)   # one world snapshot per trace entry (same length as trace)


def run_saga(steps: list[Step], world: dict, fail_at: int | None = None) -> SagaResult:
    """Run the steps in order on `world` (mutated). `fail_at` makes that step raise before it has any effect."""
    res = SagaResult("completed")
    done: list[Step] = []
    try:
        for i, step in enumerate(steps):
            if fail_at == i:
                raise StepFailed(step.name)
            step.action(world)
            done.append(step)
            res.trace.append(f"do {step.name}")
            res.visible_states.append(_snapshot(world))
    except StepFailed as e:
        res.trace.append(f"FAILED {e}")
        res.visible_states.append(_snapshot(world))      # the failure itself: nothing is undone yet
        res.status = "compensated"
        for step in reversed(done):
            step.compensate(world)
            res.trace.append(f"undo {step.name}")
            res.visible_states.append(_snapshot(world))
    return res


def _snapshot(world: dict) -> dict:
    return {k: (list(v) if isinstance(v, list) else v) for k, v in world.items()}


def order_world() -> dict:
    return {"stock": 5, "reserved": 0, "balance": 100, "shipments": []}


def order_steps(qty: int = 2, price: int = 30) -> list[Step]:
    """Reserve stock, charge the card, create the shipment."""
    return [
        Step("reserve stock", lambda w: w.update(stock=w["stock"] - qty, reserved=w["reserved"] + qty),
             lambda w: w.update(stock=w["stock"] + qty, reserved=w["reserved"] - qty)),
        Step("charge card", lambda w: w.update(balance=w["balance"] - qty * price),
             lambda w: w.update(balance=w["balance"] + qty * price)),
        Step("create shipment", lambda w: w["shipments"].append(qty),
             lambda w: w["shipments"].remove(qty)),
    ]
