import pytest

from transactions_sim import (LEVELS, Database, SerializationFailure, TransactionAborted, WouldBlock, abort_rate,
                              all_schedules, anomaly_table, dirty_write_scenario, run_schedule, scenarios,
                              serial_states)
from transactions_solutions import (find_anomaly_schedule, materialized_booking_scenario, non_serializable_schedules,
                                    run_with_retry, transfer_program)


def by_name(name):
    return next(s for s in scenarios() if s.name == name)


def test_all_schedules_counts_and_order():
    schedules = list(all_schedules([2, 2]))
    assert len(schedules) == 6 and len({tuple(s) for s in schedules}) == 6
    assert all(s.count(0) == 2 and s.count(1) == 2 for s in schedules)
    assert len(list(all_schedules([3, 3, 3]))) == 1680
    assert list(all_schedules([0, 1])) == [[1]]


def test_visibility_rules():
    db = Database("read_committed", {"x": 1})
    a, b = db.begin(), db.begin()
    a.write("x", 2)
    assert a.read("x") == 2 and b.read("x") == 1          # own write visible, uncommitted write not
    a.commit()
    assert b.read("x") == 2                                # read committed sees the new commit
    snap = Database("repeatable_read", {"x": 1})
    c, d = snap.begin(), snap.begin()
    c.write("x", 2)
    c.commit()
    assert d.read("x") == 1                                # the snapshot keeps its view
    assert snap.begin().read("x") == 2
    dirty = Database("read_uncommitted", {"x": 1})
    e, f = dirty.begin(), dirty.begin()
    e.write("x", 5)
    assert f.read("x") == 5
    e.abort()
    assert f.read("x") == 1 and dirty.committed_state() == {"x": 1}


def test_abort_discards_writes_and_blocks_further_use():
    db = Database("repeatable_read", {"x": 1})
    t = db.begin()
    t.write("x", 9)
    t.write("y", 3)
    t.abort()
    assert db.committed_state() == {"x": 1}
    with pytest.raises(TransactionAborted):
        t.read("x")
    t.abort()                                              # idempotent


def test_delete_and_select():
    db = Database("repeatable_read", {"a": 1, "b": 2})
    t = db.begin()
    t.delete("a")
    assert t.select(lambda k, v: True) == {"b": 2} and t.read("a") is None
    t.commit()
    assert db.committed_state() == {"b": 2}


def test_dirty_write_blocked_unless_disabled():
    db = Database("read_committed", {"x": 0})
    a, b = db.begin(), db.begin()
    a.write("x", 1)
    with pytest.raises(WouldBlock):
        b.write("x", 2)
    sc = dirty_write_scenario()
    bad = lambda flag: sum(sc.is_anomaly(run_schedule("read_committed", sc.initial, sc.programs, s, flag))
                           for s in all_schedules(sc.steps))
    assert bad(True) == 0 and bad(False) > 0


def test_first_committer_wins():
    db = Database("snapshot", {"x": 0})
    a, b = db.begin(), db.begin()
    a.write("x", 1)
    a.commit()
    with pytest.raises(SerializationFailure):
        b.write("x", 2)
    assert b.status == "aborted"
    plain = Database("repeatable_read", {"x": 0})
    c, d = plain.begin(), plain.begin()
    c.write("x", 1)
    c.commit()
    d.write("x", 2)                                        # repeatable read (InnoDB style) does not detect it
    d.commit()
    assert plain.committed_state() == {"x": 2}


def test_atomic_update_uses_latest_value():
    db = Database("repeatable_read", {"x": 0})
    a, b = db.begin(), db.begin()
    a.update("x", lambda v: v + 1)
    a.commit()
    assert b.update("x", lambda v: v + 1) == 2
    b.commit()
    assert db.committed_state() == {"x": 2}


def test_serializable_detects_changed_read():
    db = Database("serializable", {"x": 1, "y": 1})
    a, b = db.begin(), db.begin()
    assert a.read("x") == 1
    b.write("x", 2)
    b.commit()
    a.write("y", 5)
    with pytest.raises(SerializationFailure):
        a.commit()
    assert db.committed_state() == {"x": 2, "y": 1}


def test_serializable_own_write_not_a_conflict_and_no_false_abort():
    db = Database("serializable", {"x": 1})
    a = db.begin()
    a.write("x", 2)
    assert a.read("x") == 2
    a.commit()
    b, c = db.begin(), db.begin()
    b.read("x")
    c.write("x", 2)                                        # same value: the read result did not change
    c.commit()
    b.commit()


# the anomaly table is the chapter's main result: pin it down
EXPECTED = {
    "dirty read": [True, False, False, False, False],
    "read skew": [True, True, False, False, False],
    "lost update": [True, True, True, False, False],
    "lost update, atomic UPDATE": [False] * 5,
    "write skew": [True, True, True, True, False],
    "phantom (double booking)": [True, True, True, True, False],
}


def test_anomaly_table_matches_theory():
    table = anomaly_table()
    for name, flags in EXPECTED.items():
        assert [table[name][level][0] > 0 for level in LEVELS] == flags, name
    assert all(total > 0 for row in table.values() for _, total in row.values())


@pytest.mark.parametrize("scenario", scenarios(), ids=lambda s: s.name)
def test_serializable_always_matches_a_serial_execution(scenario):
    for schedule in all_schedules(scenario.steps):
        result = run_schedule("serializable", scenario.initial, scenario.programs, schedule)
        committed = [i for i, o in enumerate(result.outcomes) if o == "committed"]
        assert result.state in serial_states("serializable", scenario.initial, scenario.programs, committed)


def test_repeatable_read_is_not_serializable():
    assert non_serializable_schedules("repeatable_read", by_name("write skew"))
    assert non_serializable_schedules("read_committed", by_name("lost update"))
    assert not non_serializable_schedules("serializable", by_name("write skew"))


def test_abort_rate_ordering():
    rc, si, ssi = (abort_rate(level, 4, 20, 150) for level in ("read_committed", "snapshot", "serializable"))
    assert rc < si < ssi
    assert abort_rate("serializable", 4, 200, 150) < abort_rate("serializable", 4, 5, 150)
    assert abort_rate("repeatable_read", 1, 5, 20) == 0


# ---- exercise solutions
def test_transfer_preserves_total_and_nonnegative():
    initial = {"a": 100, "b": 50}
    programs = [transfer_program("a", "b", 30), transfer_program("b", "a", 80)]
    for schedule in all_schedules([4, 4]):
        r = run_schedule("serializable", initial, programs, schedule)
        assert sum(r.state.values()) == 150 and min(r.state.values()) >= 0
    solo = run_schedule("repeatable_read", initial, [transfer_program("a", "b", 500)], [0] * 5)
    assert solo.state == initial and solo.outcomes == ["aborted"]


def test_run_with_retry():
    db = Database("serializable", {"x": 0})
    interfered = []

    def fn(t):
        v = t.read("x")
        if not interfered:
            interfered.append(True)
            other = db.begin()
            other.write("x", 10)
            other.commit()
        t.write("x", v + 1)
        return v + 1

    result, attempts = run_with_retry(db, fn)
    assert (result, attempts) == (11, 2) and db.committed_state() == {"x": 11}

    def always_fails(t):
        raise SerializationFailure("no")
    with pytest.raises(RuntimeError):
        run_with_retry(db, always_fails, max_attempts=3)


def test_find_anomaly_schedule():
    s = find_anomaly_schedule("repeatable_read", by_name("write skew"))
    assert s is not None and by_name("write skew").is_anomaly(
        run_schedule("repeatable_read", by_name("write skew").initial, by_name("write skew").programs, s))
    assert find_anomaly_schedule("serializable", by_name("write skew")) is None


def test_materialized_conflict_fixes_booking_under_snapshot_but_not_repeatable_read():
    sc = materialized_booking_scenario()
    count = lambda level: sum(sc.is_anomaly(run_schedule(level, sc.initial, sc.programs, s)) for s in all_schedules(sc.steps))
    assert count("snapshot") == 0 and count("serializable") == 0
    assert count("repeatable_read") > 0


# ---- exact anomaly counts, checked against independent counting arguments
EXPECTED_COUNTS = {            # anomalous interleavings out of the total, for LEVELS in order
    "dirty read": ([3, 0, 0, 0, 0], 10),
    "read skew": ([6, 3, 0, 0, 0], 20),
    "lost update": ([4, 6, 6, 0, 0], 20),
    "lost update, atomic UPDATE": ([0, 0, 0, 0, 0], 6),
    "write skew": ([12, 18, 18, 18, 0], 20),
    "phantom (double booking)": ([12, 18, 18, 18, 0], 20),
}


def test_anomaly_table_exact_counts():
    table = anomaly_table()
    for name, (counts, total) in EXPECTED_COUNTS.items():
        assert [table[name][level] for level in LEVELS] == [(c, total) for c in counts], name


def test_exact_counts_agree_with_hand_counting():
    from itertools import combinations
    table = anomaly_table()
    # dirty read: the writer (write, abort) and a 3-step reader. The reader's first step sees the
    # aborted value only if it falls between the writer's two steps, which forces w1 = 0, w2 in {2, 3, 4}.
    dirty = sum(1 for w1, w2 in combinations(range(5), 2) if w1 < next(i for i in range(5) if i not in (w1, w2)) < w2)
    assert dirty == 3 == table["dirty read"]["read_uncommitted"][0]
    # lost update at read committed / repeatable read: A and B each (read, write, commit); the update is lost
    # iff the second committer L read before the first committer F committed (r_L < c_F) and wrote only
    # after F's commit (c_F < w_L), because a write while F is unfinished is blocked. Then c_F sits at
    # position 3 with r_F, w_F and r_L before it: 3 arrangements, times 2 choices of F = 6.
    lost = 0
    for a in combinations(range(6), 3):
        b = [i for i in range(6) if i not in a]
        for first, second in ((a, b), (b, a)):
            lost += second[0] < first[2] < second[1]
    assert lost == 6 == table["lost update"]["read_committed"][0] == table["lost update"]["repeatable_read"][0]
    # read skew at read committed: the audit's first read precedes the transfer's commit and its second follows it.
    skew = 0
    for au in combinations(range(6), 3):
        tr = [i for i in range(6) if i not in au]
        skew += au[0] < tr[2] < au[1]
    assert skew == 3 == table["read skew"]["read_committed"][0]
