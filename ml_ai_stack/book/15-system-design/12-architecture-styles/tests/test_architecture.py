import math

import numpy as np
import pytest

from architecture_solutions import (Leaderboard, cheaper_option, promote_with_retry, saga_final_states,
                                    state_as_of)
from arch_models import (always_on_cost, break_even_requests, chain_availability, chain_latency, cold_start_fraction,
                         per_service_target, serverless_cost, simulate_cold_fraction, with_retries)
from event_sourcing import (AuditTrail, CommandRejected, ConcurrencyError, CurrentStages, Event, EventStore, ModelState,
                            Snapshots, StageIndex, apply_event, handle, replay, upcast)
from saga_sim import order_steps, order_world, run_saga
from unbundled_log import (DerivedView, dual_write_outcomes, index_fold_v1, index_fold_v2, interleavings,
                           log_based_outcomes)


# ---------- arithmetic models ----------
def test_availability_chain_and_inverse():
    assert chain_availability(0.999, 1) == 0.999
    assert math.isclose(chain_availability(0.999, 10), 0.999 ** 10)
    assert math.isclose(chain_availability(per_service_target(0.999, 10), 10), 0.999)
    assert math.isclose(with_retries(0.9, 3), 0.999) and with_retries(0.9, 1) == 0.9


def test_chain_latency_grows_but_p99_of_sum_is_below_sum_of_p99s():
    one, ten = chain_latency(1), chain_latency(10)
    assert ten["p50"] > 5 * one["p50"] and ten["p99"] > one["p99"]
    assert ten["p99"] < ten["sum_of_single_p99"]
    assert abs(one["p99"] - one["sum_of_single_p99"]) < 1e-9
    assert chain_latency(3, seed=1) == chain_latency(3, seed=1)


def test_cold_start_fraction_matches_simulation():
    for rate, keep in ((0.1, 60), (1.0, 2), (0.01, 300)):
        assert abs(cold_start_fraction(rate, keep) - simulate_cold_fraction(rate, keep)) < 0.01
    assert cold_start_fraction(100, 60) < 1e-100 and cold_start_fraction(1e-9, 60) > 0.999


def test_instances_needed_scales_with_load_and_never_drops_below_one():
    from arch_models import instances_needed
    assert instances_needed(1e5, 0.2) == 1
    assert instances_needed(1e8, 0.2) == 4          # 38 req/s x 0.2 s = 7.6 busy slots / (4 x 0.6)
    assert instances_needed(1e8, 0.2, concurrency=1) == 13


def test_break_even_is_where_costs_cross():
    args = dict(duration_s=0.2, memory_gb=0.5, price_per_gb_second=0.00002, price_per_million_requests=0.4)
    n = break_even_requests(always_on_cost(1, 0.05), **args)
    assert math.isclose(serverless_cost(n, **args), always_on_cost(1, 0.05), rel_tol=1e-9)
    assert serverless_cost(n * 0.5, **args) < always_on_cost(1, 0.05) < serverless_cost(n * 2, **args)


# ---------- saga ----------
def test_saga_completes_or_restores_the_world():
    results = saga_final_states()
    assert results[None][0] == "completed" and results[None][1] == {"stock": 3, "reserved": 2, "balance": 40, "shipments": [2]}
    for fail_at in (0, 1, 2):
        status, world = results[fail_at]
        assert status == "compensated" and world == order_world()


def test_saga_exposes_intermediate_states_and_compensates_in_reverse():
    world = order_world()
    res = run_saga(order_steps(), world, fail_at=2)
    assert res.trace == ["do reserve stock", "do charge card", "FAILED create shipment", "undo charge card", "undo reserve stock"]
    assert len(res.visible_states) == len(res.trace)
    assert res.visible_states[1]["balance"] == 40 and res.visible_states[1]["shipments"] == []   # paid, not shipped
    seen = [(s["stock"], s["balance"]) for s in res.visible_states]
    # reserve, charge, FAILED (nothing undone yet), undo charge, undo reserve
    assert seen == [(3, 100), (3, 40), (3, 40), (3, 100), (5, 100)]
    assert res.visible_states[-1] == order_world()


# ---------- event sourcing ----------
def seeded_store():
    s = EventStore()
    handle(s, {"type": "Register", "model": "fraud", "version": 1, "metrics": {"accuracy": 0.90}})
    handle(s, {"type": "Register", "model": "fraud", "version": 2, "metrics": {"accuracy": 0.93}})
    handle(s, {"type": "Promote", "model": "fraud", "version": 1, "to": "production"})
    handle(s, {"type": "Promote", "model": "fraud", "version": 2, "to": "production"})
    handle(s, {"type": "Register", "model": "rank", "version": 1, "metrics": {"accuracy": 0.8}})
    return s


def test_promotion_archives_the_old_production_version():
    s = seeded_store()
    st = replay(s.read("fraud"))
    assert st.stages == {1: "archived", 2: "production"} and st.production() == 2
    assert [e.type for e in s.read("fraud")] == ["VersionRegistered"] * 2 + ["StageChanged"] * 3


def test_rejections_and_idempotent_promotion():
    s = seeded_store()
    with pytest.raises(CommandRejected):
        handle(s, {"type": "Register", "model": "fraud", "version": 1})
    with pytest.raises(CommandRejected):
        handle(s, {"type": "Promote", "model": "fraud", "version": 1, "to": "production"})     # archived
    with pytest.raises(CommandRejected):
        handle(s, {"type": "Promote", "model": "fraud", "version": 9, "to": "staging"})
    n = len(s.log)
    assert handle(s, {"type": "Promote", "model": "fraud", "version": 2, "to": "production"}) == [] and len(s.log) == n


def test_optimistic_concurrency():
    s = seeded_store()
    s.append("rank", [("VersionRegistered", {"version": 2, "metrics": {}})], 1)
    with pytest.raises(ConcurrencyError):
        s.append("rank", [("VersionRegistered", {"version": 3, "metrics": {}})], 1)


def test_retry_keeps_single_production_version():
    s = EventStore()
    for v in (1, 2):
        handle(s, {"type": "Register", "model": "m", "version": v})

    def rival(attempt):
        if attempt == 1:
            handle(s, {"type": "Promote", "model": "m", "version": 1, "to": "production"})

    events, attempts = promote_with_retry(s, "m", 2, between=rival)
    st = replay(s.read("m"))
    assert attempts == 2 and st.production() == 2 and st.stages[1] == "archived"
    assert sum(v == "production" for v in st.stages.values()) == 1


def test_projections_follow_lag_and_rebuild_equals_incremental():
    s = seeded_store()
    cur, idx, audit = CurrentStages(), StageIndex(), AuditTrail()
    assert cur.lag(s) == len(s.log)                       # nothing consumed yet: stale reads
    assert cur.stage_of("fraud", 2) is None
    for p in (cur, idx, audit):
        p.catch_up(s, limit=3)
    assert cur.lag(s) == len(s.log) - 3
    for p in (cur, idx, audit):
        p.catch_up(s)
    snapshot = ({k: dict(v) for k, v in cur.by_model.items()}, {k: set(v) for k, v in idx.index.items()}, list(audit.lines))
    for p in (cur, idx, audit):
        p.rebuild(s)
    assert snapshot == (cur.by_model, idx.index, audit.lines)
    assert idx.index["production"] == {("fraud", 2)} and ("fraud", 1) in idx.index["archived"]
    assert len(audit.lines) == len(s.log)


def test_replay_is_deterministic_and_state_as_of_is_a_prefix():
    s = seeded_store()
    assert replay(s.read("fraud")).stages == replay(s.read("fraud")).stages
    early = state_as_of(s, "fraud", 1)                    # after both registrations
    assert early.stages == {1: "staging", 2: "staging"}
    assert state_as_of(s, "fraud", 2).production() == 1
    assert state_as_of(s, "fraud", 100).stages == replay(s.read("fraud")).stages


def test_snapshots_give_the_same_state():
    s = EventStore()
    handle(s, {"type": "Register", "model": "m", "version": 1})
    for i in range(30):
        stage = "staging" if i % 2 else "production"
        handle(s, {"type": "Promote", "model": "m", "version": 1, "to": stage})
    snaps = Snapshots(s, every=5)
    state, v = snaps.load("m")
    assert state.stages == replay(s.read("m")).stages and v == s.version("m")
    handle(s, {"type": "Promote", "model": "m", "version": 1, "to": "archived"}, snaps.load)
    state2, v2 = snaps.load("m")
    assert state2.stages == replay(s.read("m")).stages and "m" in snaps.saved


def test_upcast_and_leaderboard_over_mixed_schemas():
    s = seeded_store()
    old = Event(99, "legacy", 1, "VersionRegistered", {"version": 1, "accuracy": 0.95}, schema=1)
    s.log.append(old)
    s.streams["legacy"] = [old]
    assert upcast(old).data["metrics"] == {"accuracy": 0.95}
    assert replay(s.read("legacy")).metrics == {1: {"accuracy": 0.95}}
    lb = Leaderboard()
    lb.catch_up(s)
    assert [k for k, _ in lb.top(2)] == [("legacy", 1), ("fraud", 2)]


# ---------- unbundled ----------
def test_interleavings_count_and_order():
    got = list(interleavings(["a1", "a2"], ["b1", "b2"]))
    assert len(got) == 6 and all(g.index("a1") < g.index("a2") and g.index("b1") < g.index("b2") for g in got)


def test_dual_writes_diverge_log_does_not():
    dw = dual_write_outcomes()
    assert sum(dw.values()) == 6 and dw[(1, 2)] + dw[(2, 1)] == 2
    lg = log_based_outcomes()
    assert all(a == b for a, b in lg)


def test_derived_view_rebuild_fixes_a_bug():
    log = [(1, "Hello World"), (2, "hello there")]
    v = DerivedView(index_fold_v1, dict)
    v.catch_up(log)
    assert "hello" in v.state and "Hello" in v.state and v.state["hello"] == {2}
    fixed = DerivedView(index_fold_v2, dict)
    fixed.rebuild(log)
    assert fixed.state["hello"] == {1, 2}
    log.append((3, "HELLO"))
    fixed.catch_up(log)
    assert fixed.state["hello"] == {1, 2, 3} and fixed.position == 3


def test_exercise_cheaper_option():
    args = dict(instances=1, price_per_hour=0.05, duration_s=0.2, memory_gb=0.5, price_per_gb_second=0.00002,
                price_per_million_requests=0.4)
    assert cheaper_option(1e5, **args) == "serverless" and cheaper_option(1e9, **args) == "always_on"


# ---------- sqlite store ----------
def test_sqlite_store_matches_in_memory_store_and_enforces_versions():
    from sqlite_event_store import SqliteEventStore
    mem, db = seeded_store(), SqliteEventStore()
    cmds = [{"type": "Register", "model": "fraud", "version": 1, "metrics": {"accuracy": 0.90}},
            {"type": "Register", "model": "fraud", "version": 2, "metrics": {"accuracy": 0.93}},
            {"type": "Promote", "model": "fraud", "version": 1, "to": "production"},
            {"type": "Promote", "model": "fraud", "version": 2, "to": "production"},
            {"type": "Register", "model": "rank", "version": 1, "metrics": {"accuracy": 0.8}}]
    for c in cmds:
        handle(db, c)
    assert [(e.seq, e.stream, e.version, e.type, e.data) for e in db.log] == \
           [(e.seq, e.stream, e.version, e.type, e.data) for e in mem.log]
    assert replay(db.read("fraud")).stages == replay(mem.read("fraud")).stages
    with pytest.raises(ConcurrencyError):
        db.append("fraud", [("StageChanged", {"version": 2, "to": "staging"})], expected_version=2)
    assert db.version("fraud") == 5                       # the failed append left nothing behind
    with pytest.raises(ConcurrencyError):                 # a batch that half-collides is rolled back as a whole
        db.append("fraud", [("StageChanged", {"version": 2, "to": "staging"}),
                            ("StageChanged", {"version": 2, "to": "production"})], expected_version=4)
    assert db.version("fraud") == 5
    p = CurrentStages()
    p.catch_up(db)
    assert p.stage_of("fraud", 2) == "production"
