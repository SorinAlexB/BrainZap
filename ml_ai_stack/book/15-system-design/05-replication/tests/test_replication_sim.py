import itertools
import math

import numpy as np
import pytest

from replication_sim import (LEADER, LeaderFollower, LeaderlessStore, MultiLeaderRegister,
                             VersionedKeyStore, failover_loss, lww, prefix_violations,
                             quorums_always_overlap, run_sessions, stale_read_probability,
                             vv_compare, vv_merge)
from replication_solutions import (causal_order_is_respected, count_concurrent_pairs,
                                   failed_write_visibility, lost_writes_sync_vs_async,
                                   min_write_quorum, quorum_availability)


def test_follower_applies_after_lag():
    c = LeaderFollower(lags=[1.0])
    c.write(0.0, "k", "a")
    assert c.read(LEADER, 0.0, "k") == "a"
    assert c.read(0, 0.99, "k") is None
    assert c.read(0, 1.0, "k") == "a"


def test_write_order_enforced_and_latest_value_read():
    c = LeaderFollower(lags=[0.5])
    c.write(1.0, "k", "a")
    c.write(2.0, "k", "b")
    with pytest.raises(ValueError):
        c.write(1.5, "k", "c")
    assert c.read(0, 1.6, "k") == "a"
    assert c.read(0, 2.5, "k") == "b"


def test_session_guarantees_by_strategy():
    results = {}
    for s in ["random", "sticky", "min_offset", "leader"]:
        results[s] = run_sessions(LeaderFollower(lags=[0.05, 0.3, 2.0]), 1500, s, np.random.default_rng(0))
    assert results["random"]["ryw_violation_rate"] > 0.2
    assert results["random"]["monotonic_violation_rate"] > 0.05
    assert results["sticky"]["monotonic_violation_rate"] == 0.0
    assert results["sticky"]["ryw_violation_rate"] > 0.2
    for s in ["min_offset", "leader"]:
        assert results[s]["ryw_violation_rate"] == 0.0
        assert results[s]["monotonic_violation_rate"] == 0.0
    assert results["leader"]["leader_read_share"] == 1.0
    assert results["min_offset"]["leader_read_share"] < 0.2


def test_unknown_strategy():
    with pytest.raises(ValueError):
        run_sessions(LeaderFollower(lags=[0.1]), 3, "nope", np.random.default_rng(0))


def test_failover_loss_is_rate_times_lag():
    c = LeaderFollower(lags=[0.05, 0.3, 2.0])
    for i in range(1000):
        c.write(i * 0.01, "k", i)
    assert [failover_loss(c, 9.995, f) for f in range(3)] == [5, 30, 200]
    sync = LeaderFollower(lags=[0.0])
    for i in range(1000):
        sync.write(i * 0.01, "k", i)
    assert failover_loss(sync, 9.995, 0) == 0


def test_quorum_overlap_matches_inequality_exhaustively():
    for n in range(1, 8):
        for w in range(1, n + 1):
            for r in range(1, n + 1):
                assert quorums_always_overlap(n, w, r) == (w + r > n)


def test_stale_probability_matches_enumeration():
    for n, w, r in [(3, 1, 1), (5, 2, 2), (5, 1, 3), (4, 2, 2)]:
        stale = total = 0
        for W in itertools.combinations(range(n), w):
            for R in itertools.combinations(range(n), r):
                total += 1
                stale += not set(W) & set(R)
        assert stale_read_probability(n, w, r) == pytest.approx(stale / total)
    assert stale_read_probability(5, 3, 3) == 0.0


def test_leaderless_read_repair_and_anti_entropy():
    s = LeaderlessStore(3, 2, 2)
    s.write("a", "v1", [0, 1, 2])
    s.write("b", "v1", [0, 1, 2])
    s.write("a", "v2", [0, 1])
    s.write("b", "v2", [0, 1])
    assert s.read("a", [0, 2]) == "v2"
    assert s.stale_copies("a") == 0 and s.stale_copies("b") == 1
    assert s.anti_entropy() == 1
    assert s.stale_copies("b") == 0


def test_write_below_quorum_rejected_and_read_needs_r():
    s = LeaderlessStore(3, 2, 2)
    assert s.write("a", "v", [0]) is False
    assert s.read("a", [0, 1]) is None
    with pytest.raises(ValueError):
        s.read("a", [0])


def test_siblings_ddia_cart():
    cart = VersionedKeyStore()
    c1, v1 = cart.write("cart", ["milk"], 0)
    c2, v2 = cart.write("cart", ["eggs"], 0)
    assert len(c2) == 2                      # milk and eggs are concurrent
    c1, v1 = cart.write("cart", ["milk", "flour"], v1)
    c2, v2 = cart.write("cart", sorted({x for s in c2 for x in s} | {"ham"}), v2)
    c1, v1 = cart.write("cart", sorted({x for s in c1 for x in s} | {"bacon"}), v1)
    assert v1 == 5
    assert c1 == [["eggs", "ham", "milk"], ["bacon", "eggs", "flour", "milk"]]
    assert sorted(set().union(*c1)) == ["bacon", "eggs", "flour", "ham", "milk"]


def test_overwrite_with_latest_version_leaves_one_value():
    s = VersionedKeyStore()
    _, v = s.write("k", "a", 0)
    vals, v = s.write("k", "b", v)
    assert vals == ["b"]


def test_version_vectors():
    assert vv_compare({"A": 1}, {"A": 1}) == "equal"
    assert vv_compare({"A": 1}, {"A": 2, "B": 1}) == "before"
    assert vv_compare({"A": 2, "B": 1}, {"A": 1}) == "after"
    assert vv_compare({"A": 2}, {"B": 1}) == "concurrent"
    assert vv_merge({"A": 3}, {"A": 1, "B": 2}) == {"A": 3, "B": 2}
    rng = np.random.default_rng(0)
    for _ in range(100):
        a = {k: int(rng.integers(4)) for k in "ABC"}
        b = {k: int(rng.integers(4)) for k in "ABC"}
        m = vv_merge(a, b)
        assert vv_compare(a, m) in ("before", "equal") and vv_compare(b, m) in ("before", "equal")


def test_lww_loses_causally_later_write_with_skewed_clock():
    assert lww([(1000.0, "old"), (999.97, "new")]) == "old"


def test_multi_leader_converges_lww_and_union():
    reg = MultiLeaderRegister(3)
    reg.write(0, 1.0, ["a"])
    reg.write(1, 2.0, ["b"])
    reg.write(2, 1.5, ["c"])
    assert reg.value_lww(0) == ["a"] and reg.value_lww(1) == ["b"]
    reg.sync()
    assert {tuple(reg.value_lww(i)) for i in range(3)} == {("b",)}
    assert all(reg.value_union(i) == ["a", "b", "c"] for i in range(3))


def test_lww_tie_broken_by_leader_id_identically_everywhere():
    reg = MultiLeaderRegister(2)
    reg.write(0, 5.0, ["x"])
    reg.write(1, 5.0, ["y"])
    reg.sync()
    assert reg.value_lww(0) == reg.value_lww(1) == ["y"]


def test_prefix_violations_match_closed_form():
    # reader time uniform in [0, 3) after the question; answer visible from gap + lag_a,
    # question from lag_q: violation window = [gap + lag_a, lag_q) of length 3
    got = prefix_violations(2.0, 0.05, 40_000, np.random.default_rng(0))
    assert got == pytest.approx((2.0 - 0.15) / 3, abs=0.01)
    assert prefix_violations(0.05, 2.0, 5000, np.random.default_rng(0)) == 0.0
    assert prefix_violations(1.0, 1.0, 5000, np.random.default_rng(0)) == 0.0


# --------------------------------------------------------------- solutions

def test_min_write_quorum_is_smallest_overlapping():
    for n in range(1, 8):
        for r in range(1, n + 1):
            w = min_write_quorum(n, r)
            assert quorums_always_overlap(n, w, r)
            assert w == 1 or not quorums_always_overlap(n, w - 1, r)


def test_quorum_availability():
    wa, ra = quorum_availability(5, 5, 1, 0.99)
    assert wa == pytest.approx(0.99**5) and ra == pytest.approx(1 - 0.01**5)
    wa, ra = quorum_availability(5, 3, 3, 0.99)
    assert wa == ra and wa > 0.9999
    assert quorum_availability(3, 2, 2, 1.0) == (1.0, 1.0)


def test_lost_writes_sync_vs_async():
    assert lost_writes_sync_vs_async(200, 0.5) == (100.0, 0.0)
    with pytest.raises(ValueError):
        lost_writes_sync_vs_async(-1, 0.5)


def test_causal_order():
    deps = {"answer": "question"}
    assert causal_order_is_respected(["question", "answer"], deps)
    assert not causal_order_is_respected(["answer", "question"], deps)
    assert causal_order_is_respected(["question"], deps)


def test_count_concurrent_pairs():
    vs = [{"A": 1}, {"A": 1, "B": 1}, {"A": 2}, {"B": 2}]
    assert count_concurrent_pairs(vs) == 4
    assert count_concurrent_pairs([]) == 0


def test_failed_write_visibility():
    assert failed_write_visibility(3, 2, 2, 1) == pytest.approx(2 / 3)
    assert failed_write_visibility(5, 3, 3, 0) == 0.0
    assert failed_write_visibility(5, 3, 3, 2) == pytest.approx(1 - math.comb(3, 3) / math.comb(5, 3))
    with pytest.raises(ValueError):
        failed_write_visibility(3, 2, 2, 2)


# ---------- CRDTs
def test_gcounter_and_pncounter_values():
    from crdt_sim import GCounter, PNCounter
    a, b = GCounter(), GCounter()
    a.inc("A", 3); b.inc("B", 4); a.inc("A", 2)
    assert a.merge(b).value == 9 and a.merge(b).merge(b).value == 9 and a.merge(b) == b.merge(a)
    with pytest.raises(ValueError):
        a.inc("A", -1)
    p, q = PNCounter(), PNCounter()
    p.add("A", 5); p.add("A", -2); q.add("B", -4); q.add("B", 1)
    assert p.value == 3 and q.value == -3 and p.merge(q).value == 0


@pytest.mark.parametrize("kind", ["gcounter", "pncounter", "orset", "lwwset"])
def test_merge_laws_and_convergence_on_random_runs(kind):
    from crdt_sim import check_laws
    r = check_laws(kind, 120, seed=3)
    assert r == {"commutative": 120, "associative": 120, "idempotent": 120, "converges": 120}


def test_gcounter_value_equals_total_increments_after_full_gossip():
    import random
    from crdt_sim import GCounter, merge_all
    rnd = random.Random(0)
    reps = {n: GCounter() for n in "ABC"}
    total = 0
    for _ in range(100):
        n = rnd.choice("ABC"); k = rnd.randint(1, 4)
        reps[n].inc(n, k); total += k
    merged = merge_all(list(reps.values()), rnd)
    assert merged.value == total


def test_orset_keeps_concurrent_add_but_lww_set_loses_it():
    from crdt_sim import LWWSet, ORSet
    a = ORSet(); a.add("A", "x")
    b = ORSet().merge(a)
    a.remove("x")
    b.add("B", "x")
    assert a.merge(b).elements == {"x"} == b.merge(a).elements
    a2 = ORSet(); a2.add("A", "x"); a2.remove("x")                     # a plain remove of an observed add
    assert a2.elements == set() and a2.merge(a2).elements == set()
    la = LWWSet(); la.add("x", 1.0)
    lb = LWWSet().merge(la)
    la.remove("x", 4.0)
    lb.add("x", 3.0)
    assert la.merge(lb).elements == set()                              # remover's clock is ahead: the add is lost
    lb2 = LWWSet().merge(la); lb2.add("x", 5.0)
    assert la.merge(lb2).elements == {"x"}                             # but with a bigger timestamp it wins


def test_lww_register_ties_break_by_replica_and_skew_loses_later_write():
    from crdt_sim import LWWRegister
    from replication_solutions import lww_register_loses
    a, b = LWWRegister(), LWWRegister()
    a.set("blue", 5.0, "A"); b.set("green", 5.0, "B")
    assert a.merge(b).value == b.merge(a).value == "green"
    assert lww_register_loses(10.0, 11.0) == ("new", True)
    assert lww_register_loses(10.0, 9.5) == ("old", False)
