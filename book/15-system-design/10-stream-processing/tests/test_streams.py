import itertools
import random
from collections import Counter

import pytest

from delivery_semantics import STRATEGIES, run_consumer
from event_log import AckQueue, Broker
from stream_solutions import (add_event_to_sessions, catch_up_time, dedupe_by_id, hopping_counts, simulate_catch_up,
                              smallest_bound)
from stream_table_join import Click, ProfileUpdate, join_as_of_event_time, join_in_arrival_order
from stream_windows import (Event, WatermarkWindower, count_error, exact_counts, hopping, make_events,
                            processing_time_counts, sessions, tumbling)


# ---------- log and broker ----------
def test_same_key_same_partition_and_per_key_order_kept():
    b = Broker(4)
    for i in range(40):
        b.produce(f"user{i % 5}", i)
    for k in range(5):
        parts = {r.partition for log in b.logs for r in log if r.key == f"user{k}"}
        assert len(parts) == 1
        vals = [r.value for log in b.logs for r in log if r.key == f"user{k}"]
        assert vals == sorted(vals)
    assert [r.offset for r in b.logs[0]] == list(range(len(b.logs[0])))


def test_consumer_groups_are_independent_and_replay_works():
    b = Broker(1)
    for i in range(10):
        b.produce("k", i)
    first = b.poll("g1", 0, 4)
    b.commit("g1", 0, first[-1].offset + 1)
    assert [r.value for r in b.poll("g1", 0, 100)] == list(range(4, 10))
    assert [r.value for r in b.poll("g2", 0, 100)] == list(range(10))
    assert b.lag("g1") == 6 and b.lag("g2") == 10
    b.seek("g1", 0, 0)
    assert b.lag("g1") == 10


def test_compaction_keeps_latest_and_materialize_is_unchanged():
    b = Broker(2)
    for i in range(30):
        b.produce(f"k{i % 4}", i)
    b.produce("k1", None)                                  # tombstone
    before = b.materialize()
    n_before = sum(map(len, b.logs))
    b.compact()
    assert b.materialize() == before and "k1" not in before
    assert sum(map(len, b.logs)) == 3 < n_before


def test_ack_queue_cannot_replay():
    q = AckQueue()
    q.send("a"), q.send("b")
    assert q.receive_and_ack() == "a" and q.receive_and_ack() == "b" and q.receive_and_ack() is None


# ---------- windows ----------
def test_tumbling_and_hopping_assignment():
    assert tumbling(12.5, 10) == [(10, 20)] and tumbling(10, 10) == [(10, 20)] and tumbling(0, 10) == [(0, 10)]
    for t in (0.0, 3.0, 12.0, 17.5, 99.9):
        ws = hopping(t, 10, 5)
        assert len(ws) == 2 and all(s <= t < e for s, e in ws)
    assert hopping(12, 10, 5) == [(5, 15), (10, 20)]
    assert hopping(7, 10, 10) == tumbling(7, 10)
    assert len(hopping(7, 10, 3)) in (3, 4) and all(s <= 7 < e for s, e in hopping(7, 10, 3))


def test_sessions():
    assert sessions([1, 2, 3, 10, 11, 30], 5) == [(1, 3, 3), (10, 11, 2), (30, 30, 1)]
    assert sessions([5, 1, 3], 2) == [(1, 5, 3)]
    assert sessions([], 5) == []
    assert sessions([0, 5], 5) == [(0, 5, 2)] and sessions([0, 5.1], 5) == [(0, 0, 1), (5.1, 5.1, 1)]


def test_make_events_is_sorted_by_arrival_and_out_of_order_by_event_time():
    ev = make_events(500, seed=3)
    assert [e.arrival for e in ev] == sorted(e.arrival for e in ev)
    times = [e.event_time for e in ev]
    assert times != sorted(times) and all(e.arrival >= e.event_time for e in ev)
    assert ev == make_events(500, seed=3)


def test_processing_time_windows_are_wrong_event_time_windows_are_exact():
    ev = make_events(3000, seed=1)
    truth = exact_counts(ev, lambda t: tumbling(t, 10))
    assert sum(truth.values()) == 3000
    assert count_error(truth, processing_time_counts(ev, 10)) > 0.05
    w = WatermarkWindower(lambda t: tumbling(t, 10), bound=1e9)       # waits forever: nothing is late
    for e in ev:
        w.process(e)
    w.flush()
    assert w.final_counts() == truth and not w.late


def test_watermark_trades_lateness_for_latency():
    ev = make_events(3000, seed=1)
    truth = exact_counts(ev, lambda t: tumbling(t, 10))
    errors = []
    for bound in (0, 2, 5, 10, 40, 80):
        w = WatermarkWindower(lambda t: tumbling(t, 10), bound)
        for e in ev:
            w.process(e)
        w.flush()
        errors.append(count_error(truth, w.final_counts()))
        assert abs(errors[-1] - len(w.late) / len(ev)) < 1e-12           # error is exactly the dropped events
    assert errors == sorted(errors, reverse=True) and errors[0] > 0.1 and errors[-1] == 0.0


def test_allowed_lateness_emits_updates_and_recovers_counts():
    ev = make_events(3000, seed=1)
    truth = exact_counts(ev, lambda t: tumbling(t, 10))
    w = WatermarkWindower(lambda t: tumbling(t, 10), 5, allowed_lateness=100)
    for e in ev:
        w.process(e)
    w.flush()
    assert any(r.kind == "update" for r in w.results)
    assert w.final_counts() == truth


def test_window_fires_only_after_the_watermark_passes():
    w = WatermarkWindower(lambda t: tumbling(t, 10), bound=2)
    for t in (1, 5, 11):
        w.process(Event(int(t), "a", t, t))
    assert w.results == []                                    # watermark 9 < 10
    w.process(Event(99, "a", 12.5, 12.5))
    assert [(r.window, r.count) for r in w.results] == [((0, 10), 2)]
    w.process(Event(100, "a", 3, 13))                         # late: window [0,10) already fired
    assert len(w.late) == 1


# ---------- delivery semantics ----------
def keys60(seed=5):
    rng = random.Random(seed)
    return [rng.choice("abc") for _ in range(60)]


def test_no_crashes_every_strategy_is_exact():
    for s in STRATEGIES:
        out = run_consumer(keys60(), s, crash_rate=0.0)
        assert out.state_correct and out.sink_messages == 60 and out.crashes == 0


def test_crashes_at_most_once_loses_at_least_once_duplicates():
    amo = [run_consumer(keys60(), "at_most_once", 0.05, s) for s in range(60)]
    alo = [run_consumer(keys60(), "at_least_once", 0.05, s) for s in range(60)]
    assert sum(o.missing for o in amo) > 0 and sum(o.extra for o in amo) == 0
    assert sum(o.extra for o in alo) > 0 and sum(o.missing for o in alo) == 0


def test_idempotent_and_checkpoint_state_exact_under_crashes():
    for s in range(60):
        for strat in ("idempotent", "checkpoint"):
            out = run_consumer(keys60(), strat, 0.08, s)
            assert out.state_correct, (strat, s)
    idem = [run_consumer(keys60(), "idempotent", 0.08, s) for s in range(60)]
    assert all(o.sink_messages == o.sink_distinct == 60 for o in idem)
    chk = [run_consumer(keys60(), "checkpoint", 0.08, s) for s in range(60)]
    assert sum(o.sink_messages - o.sink_distinct for o in chk) > 0       # replayed sink writes


def test_unknown_strategy_rejected():
    with pytest.raises(ValueError):
        run_consumer(["a"], "exactly_once_magic")


# ---------- stream-table join ----------
def test_arrival_order_join_depends_on_the_race_event_time_join_does_not():
    update = ProfileUpdate("u", "FR", 100.0)
    first = Click(1, "u", 99.0)
    second = Click(2, "u", 101.0)
    seed_row = ProfileUpdate("u", "DE", 0.0)
    items = [seed_row, update, first, second]
    arrival_results, event_results = set(), set()
    for perm in itertools.permutations(items):
        a = join_in_arrival_order(list(perm))
        e = join_as_of_event_time(list(perm))
        arrival_results.add(tuple(sorted(a.items(), key=str)))
        event_results.add(tuple(sorted(e.items())))
    assert len(arrival_results) > 1
    assert event_results == {((1, "DE"), (2, "FR"))}


# ---------- exercises ----------
def test_hopping_counts_total():
    ev = make_events(400, seed=2)
    for size, hop in ((10, 10), (10, 5), (12, 4)):
        assert sum(hopping_counts(ev, size, hop).values()) == 400 * size // hop


def test_catch_up_time_matches_simulation():
    assert catch_up_time(10, 30, 20) == 10 and catch_up_time(10, 10, 5) == float("inf")
    assert simulate_catch_up(10, 30, 20) == 10
    assert simulate_catch_up(5, 20, 12) == 4


def test_add_event_merges_sessions():
    rng = random.Random(1)
    for _ in range(50):
        times = [rng.uniform(0, 100) for _ in range(12)]
        s = []
        for t in times:
            s = add_event_to_sessions(s, t, 6)
        assert s == sessions(times, 6)
    assert add_event_to_sessions([(0, 3, 2), (8, 9, 2)], 5.5, 3) == [(0, 9, 5)]


def test_dedupe_by_id_bounded_memory():
    assert dedupe_by_id([1, 2, 1, 3, 2, 4], 10) == [1, 2, 3, 4]
    assert dedupe_by_id([1, 2, 3, 4, 1], 2) == [1, 2, 3, 4, 1]          # duplicate too far apart
    assert dedupe_by_id([], 3) == []


def test_smallest_bound_matches_scan():
    ev = make_events(2000, seed=4)
    cands = [0, 1, 2, 5, 10, 20, 40, 80]
    truth = exact_counts(ev, lambda t: tumbling(t, 10))

    def err(b):
        w = WatermarkWindower(lambda t: tumbling(t, 10), b)
        for e in ev:
            w.process(e)
        w.flush()
        return count_error(truth, w.final_counts())

    for target in (0.2, 0.05, 0.0):
        expected = next((b for b in cands if err(b) <= target), None)
        assert smallest_bound(ev, 10, target, cands) == expected
