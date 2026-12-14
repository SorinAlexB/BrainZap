"""Reference solutions for the chapter 15.7 exercises.

Exercise 1 (written part). Atomicity means a transaction either applies all of
its writes or none. The transfer aborts before touching either account when the
balance is too low, and the database discards the writes of an aborted
transaction, so no money is created or destroyed.

Exercise 2 (written part). Retrying is safe only if the transaction has no side
effects outside the database (an email, a payment call) and the failure was
transient. A network error after the commit was sent makes a retry run the
work twice unless the operation is idempotent.

Exercise 4 (written part). Materialising the conflict turns "no row exists for
this slot" (a phantom, invisible to locks) into "this row was changed", which
first-committer-wins can detect. The cost is a table of every room and slot.

Exercise 5 (written part). A schedule is non-serializable when the final state
is not the result of running the committed transactions one after another in
any order.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from transactions_sim import (Database, Scenario, TransactionAborted, all_schedules, run_schedule,
                              serial_states)


def transfer_program(src: str, dst: str, amount: int):
    """A transaction moving `amount` from `src` to `dst`; it aborts if funds are short."""
    def prog(t, seen):
        balance = t.read(src)
        yield
        if balance < amount:
            t.abort()
            return
        t.write(src, balance - amount)
        yield
        t.write(dst, t.read(dst) + amount)
        yield
        t.commit()
    return prog


def run_with_retry(db: Database, fn: Callable[[Any], Any], max_attempts: int = 5) -> tuple[Any, int]:
    """Run fn(txn) and commit, retrying when the database aborts the transaction.
    Returns (result of the successful attempt, attempts used)."""
    for attempt in range(1, max_attempts + 1):
        t = db.begin()
        try:
            result = fn(t)
            t.commit()
            return result, attempt
        except TransactionAborted:
            t.abort()
    raise RuntimeError(f"gave up after {max_attempts} attempts")


def find_anomaly_schedule(level: str, scenario: Scenario) -> list[int] | None:
    """The first interleaving (in enumeration order) that shows the scenario's anomaly, or None."""
    for schedule in all_schedules(scenario.steps):
        if scenario.is_anomaly(run_schedule(level, scenario.initial, scenario.programs, schedule)):
            return schedule
    return None


def materialized_booking_scenario() -> Scenario:
    """Room booking made safe under snapshot isolation: both transactions must write the
    same pre-created row for the slot, so one of them hits first-committer-wins."""
    def book(me):
        def prog(t, seen):
            free = t.read("slot:A:9") == "free"
            yield
            if free:
                t.write("slot:A:9", me)
                t.write(f"booking_{me}", {"room": "A", "slot": 9, "who": me})
            yield
            t.commit()
        return prog

    return Scenario("booking with a slot row", {"slot:A:9": "free"}, [book("alice"), book("bob")], [3, 3],
                    lambda r: sum(isinstance(v, dict) for v in r.state.values()) > 1)


def non_serializable_schedules(level: str, scenario: Scenario) -> list[list[int]]:
    """Interleavings whose final state is not the result of any serial execution
    of the transactions that committed."""
    bad = []
    for schedule in all_schedules(scenario.steps):
        result = run_schedule(level, scenario.initial, scenario.programs, schedule)
        committed = [i for i, o in enumerate(result.outcomes) if o == "committed"]
        if result.state not in serial_states(level, scenario.initial, scenario.programs, committed):
            bad.append(schedule)
    return bad
