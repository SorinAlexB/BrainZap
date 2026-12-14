import math
import sqlite3

import pytest

from dataflow_correctness import (FeatureView, TransferWorld, batch_value, claim_check_then_insert, claim_via_log,
                                  find_difference, make_corpus, make_spend_events, merkle_levels, oversell_sim,
                                  partition_of, rate_experiment, route_to_new, rows_from_balances, run_schedule,
                                  run_transfers, search_work, serve)
from dataflow_solutions import (crash_safe_fraction, idempotent_credit, lag_when_stale_view_replayed,
                                merkle_comparisons_by_size, ramp_is_monotone)


def test_both_views_equal_batch_at_every_prefix_and_replay_matches():
    log = make_spend_events(400, 3)
    old, new = FeatureView(7), FeatureView(30)
    for upto in (100, 250, 400):
        old.catch_up(log[:upto]); new.catch_up(log[:upto])
        today = log[upto - 1][0]
        for u in range(20):
            assert old.value(u, today) == batch_value(log[:upto], 7, u, today)
            assert new.value(u, today) == batch_value(log[:upto], 30, u, today)
    late = FeatureView(30)
    late.catch_up(log)
    assert all(late.value(u, today) == new.value(u, today) for u in range(20))


def test_routing_ramp_and_rollback():
    assert all(serve(FeatureView(7), FeatureView(30), u, 0, 0)[0] == "old" for u in range(50))
    assert all(serve(FeatureView(7), FeatureView(30), u, 0, 100)[0] == "new" for u in range(50))
    share = sum(route_to_new(u, 50) for u in range(2000)) / 2000
    assert 0.45 < share < 0.55
    assert ramp_is_monotone([0, 10, 50, 100])


def test_subscribe_never_fails_and_staleness_is_bounded():
    r = rate_experiment(3000, 1)
    assert r["a_failed"] > 0.1 * 3000 and r["b_failed"] == 0
    assert r["b_max_stale"] <= r["stale_bound"] and r["b_p99"] < r["a_p99"]


def test_write_read_crossover_direction():
    c = make_corpus(200, 0)
    scan_rare, idx_rare = search_work(c, 0.0005, "scan", 0), search_work(c, 0.0005, "index", 0)
    scan_busy, idx_busy = search_work(c, 1, "scan", 0), search_work(c, 1, "index", 0)
    assert scan_rare < idx_rare and idx_busy < scan_busy
    assert search_work(c, 10, "cache", 0) < search_work(c, 10, "scan", 0)


def test_duplicates_without_ids_zero_with_ids():
    a = run_transfers(500, 0, 0.3, use_ids=False)
    b = run_transfers(500, 0, 0.3, use_ids=True)
    assert a["duplicates"] > 0 and b["duplicates"] == 0 and b["applied"] == 500
    assert run_transfers(200, 0, 0.0, use_ids=False)["duplicates"] == 0
    assert a["attempts"] == b["attempts"]


def test_unique_claims_any_interleaving_vs_racy():
    import random
    rng = random.Random(1)
    claims = [(i, f"u{i}", f"name{rng.randrange(15)}") for i in range(60)]
    first = {}
    for rid, _u, name in claims:
        first.setdefault(name, rid)
    for s in range(50):
        assert claim_via_log(claims, 3, s) == first
    assert partition_of("alice", 5) == partition_of("alice", 5)
    dup = sum(any(len(v) > 1 for v in claim_check_then_insert(claims, s).values()) for s in range(50))
    assert dup > 0


def test_multi_partition_transfers_survive_200_crash_schedules():
    for seed in range(200):
        r = run_schedule(seed)
        assert r["finished"] and r["conserved"] and r["exact"]
    assert sum(run_schedule(s)["duplicate_events"] for s in range(20)) > 0


def test_transfer_world_applies_duplicates_once():
    w = TransferWorld(4, 2, [(0, 0, 1, 10)])
    w.part_logs[0].append((0, "debit", 0, -10))
    w.part_logs[0].append((0, "debit", 0, -10))          # a duplicate event
    w.part_logs[1].append((0, "credit", 1, 10))
    for _ in range(10):
        for p in range(2):
            w.step_account(p)
    assert w.balance[0] == 90 and w.balance[1] == 110


def test_timeliness_versus_integrity():
    for lag in (0, 1, 5, 20):
        r = oversell_sim(100, 20, lag)
        assert r["oversold_log"] == 0 and r["accepted_log"] == 20
        assert r["oversold_check"] == lag


def test_merkle_root_equality_and_exact_localisation():
    rows = rows_from_balances({f"a{i}": i for i in range(1000)})
    a = merkle_levels(rows)
    assert find_difference(a, merkle_levels(list(rows))) == (None, 1)
    for target in (0, 1, 617, 998, 999):
        r2 = list(rows)
        r2[target] = r2[target] + b"x"
        idx, comps = find_difference(a, merkle_levels(r2))
        assert idx == target and comps <= 2 * math.ceil(math.log2(1000)) + 1
    odd = merkle_levels([b"a", b"b", b"c"])
    assert len(odd[0]) == 3 and len(odd[-1]) == 1


def test_solutions():
    behind, same = lag_when_stale_view_replayed()
    assert behind == 200 and same
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE applied (request_id INTEGER PRIMARY KEY)")
    db.execute("CREATE TABLE balances (account INTEGER PRIMARY KEY, amount INTEGER)")
    db.execute("INSERT INTO balances VALUES (1, 0)")
    assert idempotent_credit(db, 7, 1, 5) and not idempotent_credit(db, 7, 1, 5)
    assert db.execute("SELECT amount FROM balances").fetchone()[0] == 5
    assert crash_safe_fraction(20, 0.3) == 1.0
    rows = merkle_comparisons_by_size([16, 256, 4096])
    assert [h for _, h, _ in rows] == [4, 8, 12] and all(c <= 2 * h + 1 for _, h, c in rows)
