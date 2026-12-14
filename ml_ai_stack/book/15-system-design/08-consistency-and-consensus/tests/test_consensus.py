import itertools
import random

import pytest

from consensus_solutions import (blocking_cases, committed_entry_survives, minimal_failing_history,
                                 minority_entry_vanishes, split_vote_rate, strongest_model)
from linearizability_check import (INF, Op, brute_force_check, cas, check, corrupt_one_read, is_linearizable,
                                   random_linearizable_history, read, write)
from logical_clocks import (Process, run_script, simulate_total_order_broadcast, total_order, vector_before)
from raft_sim import Cluster, chaos_run
from replicated_register import PartitionedRegister, Unavailable
from two_phase_commit import apply_decision, cooperative_termination, run_two_phase_commit


# ---------- linearizability ----------
def test_stale_read_after_completed_write_is_not_linearizable():
    h = [write("a", 1, 0, 1), read("b", None, 2, 3)]
    assert not is_linearizable(h)
    assert check(h, mode="sequential") is not None           # allowed if reads may be ordered before the write
    assert check(h, mode="any_order") is not None


def test_overlapping_operations_may_go_either_way():
    h = [write("a", 1, 0, 4), read("b", None, 1, 2), read("c", 1, 3, 5)]
    assert is_linearizable(h)
    order = check(h)
    assert [o.kind for o in order] == ["read", "write", "read"]


def test_read_cannot_go_back_in_time():
    h = [write("a", 1, 0, 10), read("b", 1, 1, 2), read("c", None, 3, 4)]
    assert not is_linearizable(h)


def test_cas_semantics():
    ok = [cas("a", None, 1, True, 0, 1), cas("b", None, 2, False, 2, 3), read("c", 1, 4, 5)]
    assert is_linearizable(ok)
    both_win = [cas("a", None, 1, True, 0, 1), cas("b", None, 2, True, 2, 3)]
    assert not is_linearizable(both_win)
    concurrent_both_win = [cas("a", None, 1, True, 0, 5), cas("b", None, 2, True, 0, 5)]
    assert not is_linearizable(concurrent_both_win)


def test_pending_operation_may_or_may_not_take_effect():
    took_effect = [write("a", 1, 0, INF), read("b", 1, 5, 6)]
    never = [write("a", 1, 0, INF), read("b", None, 5, 6)]
    assert is_linearizable(took_effect) and is_linearizable(never)
    impossible = [write("a", 1, 0, INF), read("b", 2, 5, 6)]
    assert not is_linearizable(impossible)
    assert check([]) == []


def test_mode_hierarchy_on_random_histories():
    rng = random.Random(3)
    for _ in range(80):
        h = corrupt_one_read(rng, random_linearizable_history(rng, 6))
        lin, seq, anyo = (check(h, mode=m) is not None for m in ("linearizable", "sequential", "any_order"))
        assert (not lin or seq) and (not seq or anyo)


def test_checker_matches_brute_force():
    rng = random.Random(11)
    verdicts = set()
    for _ in range(150):
        h = random_linearizable_history(rng, rng.randint(2, 6))
        if rng.random() < 0.7:
            h = corrupt_one_read(rng, h)
        for mode in ("linearizable", "sequential", "any_order"):
            fast = check(h, mode=mode) is not None
            assert fast == brute_force_check(h, mode=mode)
            verdicts.add((mode, fast))
    assert len(verdicts) == 6        # both outcomes occurred in every mode


def test_unmodified_histories_are_linearizable():
    rng = random.Random(5)
    for _ in range(100):
        assert is_linearizable(random_linearizable_history(rng, 8))


def test_witness_is_a_legal_order():
    h = [write("a", 1, 0, 2), write("b", 2, 1, 3), read("c", 2, 4, 5)]
    order = check(h)
    assert order is not None and len(order) == 3 and order[-1].kind == "read"


# ---------- CAP demonstration ----------
def partition_script(mode):
    r = PartitionedRegister(mode, n=3, initial=0)
    r.partition({0}, {1, 2})
    r.write("alice", 1, 1)
    outcome = None
    try:
        outcome = r.read("bob", 0)
    except Unavailable:
        outcome = "unavailable"
    return r, outcome


def test_cp_refuses_minority_and_stays_linearizable():
    r, outcome = partition_script("cp")
    assert outcome == "unavailable" and r.refused == 1
    assert is_linearizable(r.history, initial=0)


def test_ap_answers_but_returns_stale_value():
    r, outcome = partition_script("ap")
    assert outcome == 0 and r.refused == 0
    assert not is_linearizable(r.history, initial=0)
    r.heal()
    assert r.read("bob", 0) == 1


def test_cp_majority_side_keeps_working_after_partition_moves():
    r = PartitionedRegister("cp", n=3, initial=0)
    r.partition({0, 1}, {2})
    r.write("a", 0, 7)
    r.partition({1, 2}, {0})              # node 1 was in the previous majority, so quorums intersect
    assert r.read("b", 2) == 7
    assert is_linearizable(r.history, initial=0)


# ---------- clocks ----------
SCRIPT = [("local", "a1", "A"), ("send", "a2", "A", "m1"), ("recv", "b1", "B", "m1"),
          ("local", "c1", "C"), ("send", "b2", "B", "m2"), ("recv", "c2", "C", "m2")]


def test_lamport_respects_causality_but_not_the_converse():
    ev = run_script(["A", "B", "C"], SCRIPT)
    assert ev["a1"]["lamport"] < ev["a2"]["lamport"] < ev["b1"]["lamport"] < ev["b2"]["lamport"] < ev["c2"]["lamport"]
    # c1 is concurrent with a2 and b1 yet has a smaller timestamp than b1
    assert not vector_before(ev["c1"]["vector"], ev["b1"]["vector"])
    assert not vector_before(ev["b1"]["vector"], ev["c1"]["vector"])
    assert ev["c1"]["lamport"] < ev["b1"]["lamport"]


def test_vector_clocks_characterise_happened_before():
    ev = run_script(["A", "B", "C"], SCRIPT)
    assert vector_before(ev["a1"]["vector"], ev["c2"]["vector"])
    assert vector_before(ev["a2"]["vector"], ev["b1"]["vector"])
    assert not vector_before(ev["c2"]["vector"], ev["a1"]["vector"])
    p = Process("A", ["A", "B"])
    assert p.local_event()[0] == 1 and p.receive((10, {"A": 0, "B": 4}))[0] == 11


def test_total_order_is_a_linear_extension_of_causality():
    ev = run_script(["A", "B", "C"], SCRIPT)
    order = total_order(ev)
    assert sorted(order) == sorted(ev)
    pos = {e: i for i, e in enumerate(order)}
    for x, y in itertools.permutations(ev, 2):
        if vector_before(ev[x]["vector"], ev[y]["vector"]):
            assert pos[x] < pos[y]


def test_total_order_broadcast_all_nodes_deliver_same_sequence():
    names = ["n0", "n1", "n2", "n3"]
    msgs = {n: [f"{n}-{k}" for k in range(3)] for n in names}
    for seed in range(40):
        out = simulate_total_order_broadcast(names, msgs, seed)
        first = out[names[0]]
        assert len(first) == 12
        assert all(out[n] == first for n in names)
        assert first == sorted(first)                                  # delivery follows (timestamp, sender)
        for n in names:                                                # each sender's own order is kept
            mine = [p for _, s, p in first if s == n]
            assert mine == msgs[n]


# ---------- two-phase commit ----------
def test_2pc_commit_and_abort():
    ok = run_two_phase_commit({"a": True, "b": True, "c": True})
    assert set(ok.states.values()) == {"committed"} and ok.coordinator_decision == "commit"
    no = run_two_phase_commit({"a": True, "b": False, "c": True})
    assert set(no.states.values()) == {"aborted"} and no.coordinator_decision == "abort"


def test_2pc_blocks_when_coordinator_dies_after_votes():
    out = run_two_phase_commit({"a": True, "b": True, "c": True}, crash="after_votes")
    assert out.in_doubt == ["a", "b", "c"]
    decision, why = cooperative_termination(out.states)
    assert decision is None and "blocked" in why
    # the coordinator recovers, finds no decision logged, and aborts (presumed abort)
    assert set(apply_decision(out.states, "abort").values()) == {"aborted"}


def test_2pc_partial_decision_lets_peers_finish():
    out = run_two_phase_commit({"a": True, "b": True, "c": True}, crash="after_decision", decision_reaches=1)
    assert out.states == {"a": "committed", "b": "prepared", "c": "prepared"}
    decision, _ = cooperative_termination(out.states)
    assert decision == "commit"
    none_reached = run_two_phase_commit({"a": True, "b": True}, crash="after_decision", decision_reaches=0)
    assert cooperative_termination(none_reached.states)[0] is None


def test_2pc_crash_before_prepare_is_harmless():
    out = run_two_phase_commit({"a": True, "b": True}, crash="before_prepare")
    assert out.in_doubt == [] and cooperative_termination(out.states)[0] == "abort"


def test_2pc_never_disagrees():
    names = ["a", "b", "c"]
    for votes in itertools.product([True, False], repeat=3):
        for crash in ("before_prepare", "after_votes", "after_decision", None):
            for reach in ([0, 1, 2, 3] if crash == "after_decision" else [None]):
                out = run_two_phase_commit(dict(zip(names, votes)), crash, reach)
                decision, _ = cooperative_termination(out.states)
                states = apply_decision(out.states, decision) if decision else out.states
                assert not ({"committed", "aborted"} <= set(states.values()))


# ---------- Raft ----------
def test_a_leader_is_elected_with_random_timeouts():
    times = []
    for seed in range(60):
        c = Cluster(seed=seed)
        t = c.run_until_leader()
        assert t is not None
        times.append(t)
    assert max(times) < 100 and not c.violations


def test_fixed_timeouts_split_the_vote_forever():
    c = Cluster(seed=1, timeout=(15, 15), delay=(1, 1))
    assert c.run_until_leader(300) is None
    assert max(n.term for n in c.nodes) > 10


def test_log_replication_commits_on_every_node():
    c = Cluster(seed=2)
    c.run_until_leader()
    for k in range(5):
        c.submit(f"x{k}")
        c.run(10)
    c.run(30)
    logs = c.logs()
    assert all(log == logs[0] for log in logs)
    assert all(n.commit == len(logs[0]) for n in c.nodes)
    assert [e[1] for e in logs[0]][1:] == [f"x{k}" for k in range(5)]


def test_leader_crash_triggers_new_term_and_old_leader_steps_down():
    c = Cluster(seed=4)
    c.run_until_leader()
    old = c.leader()
    term = c.nodes[old].term
    c.crash(old)
    c.run(60)
    new = c.leader()
    assert new is not None and new != old and c.nodes[new].term > term
    c.restart(old)
    c.run(40)
    assert c.nodes[old].role == "follower" and c.nodes[old].term == c.nodes[new].term


def test_minority_cannot_commit_and_its_entries_vanish():
    assert all(minority_entry_vanishes(s) for s in range(5))


def test_committed_entries_survive_leader_crash():
    assert all(committed_entry_survives(s) for s in range(8))


def test_safety_under_chaos():
    for seed in range(40):
        c = chaos_run(seed)
        assert c.violations == []
        assert all(len(v) <= 1 for v in c.leaders_by_term.values())


def test_broken_vote_rule_violates_safety():
    bad = [s for s in range(40) if chaos_run(s, unsafe_vote=True).violations]
    assert len(bad) >= 5


# ---------- exercise solutions ----------
def test_strongest_model():
    assert strongest_model([write("a", 1, 0, 1), read("b", 1, 2, 3)]) == "linearizable"
    assert strongest_model([write("a", 1, 0, 1), read("b", None, 2, 3)]) == "sequential"
    stale_twice = [write("a", 1, 0, 1), read("a", 1, 2, 3), read("a", None, 4, 5)]
    assert strongest_model(stale_twice) == "any_order"
    assert strongest_model([read("a", 9, 0, 1)]) == "none"


def test_blocking_cases_only_all_yes():
    cases = blocking_cases(3)
    assert cases and all(all(v) for v, _, _ in cases)
    assert {c for _, c, _ in cases} == {"after_votes", "after_decision"}
    assert all(r == 0 for _, c, r in cases if c == "after_decision")


def test_minimal_failing_history():
    h = [write("a", 1, 0, 1), write("b", 2, 2, 3), read("c", 9, 10, 11), read("a", 2, 12, 13), read("a", None, 20, 21)]
    small = minimal_failing_history(h)
    assert not is_linearizable(small) and len(small) < len(h)
    assert all(is_linearizable(small[:i] + small[i + 1:]) for i in range(len(small)))
    with pytest.raises(ValueError):
        minimal_failing_history([write("a", 1, 0, 1)])


def test_wider_timeouts_reduce_split_votes():
    narrow = split_vote_rate((10, 11), range(30))
    wide = split_vote_rate((10, 30), range(30))
    assert wide < narrow


def test_leader_append_only_check_detects_a_rewritten_log():
    c = Cluster(n=5, seed=3)
    assert c.run_until_leader() is not None
    assert c.submit("a") and c.submit("b")
    for _ in range(5):
        c.tick()
    assert c.violations == []
    leader = c.nodes[c.leader()]
    assert len(leader.log) >= 2
    leader.log.pop()                       # a buggy leader that deletes an entry of its own log
    c._check()
    assert any("changed its own log" in v for v in c.violations)


# ---------- side channels, quorum registers, causal replicas, id generators, lock blocking, coordination
def test_upload_race_fails_without_fix_and_never_with_it():
    from replicated_register import upload_race
    bad = upload_race(5000, 0.5, 0.2, seed=2)
    assert bad["failures"] > 0
    assert abs(bad["failures"] / 5000 - 0.5 * 5 / 7) < 0.03                      # P(follower) x P(queue < lag)
    assert upload_race(5000, 0.5, 0.2, seed=2, fix="leader")["failures"] == 0
    pos = upload_race(5000, 0.5, 0.2, seed=2, fix="position")
    assert pos["failures"] == 0 and pos["mean_wait"] > 0


def test_quorum_counterexample_is_rejected_and_read_repair_accepted():
    from replicated_register import quorum_counterexample, random_quorum_history
    assert not is_linearizable(quorum_counterexample(read_repair=False).history)
    assert is_linearizable(quorum_counterexample(read_repair=True).history)
    assert sum(not is_linearizable(random_quorum_history(s, False)) for s in range(200)) > 0
    assert all(is_linearizable(random_quorum_history(s, True)) for s in range(200))


def test_causal_replica_never_shows_effect_before_cause():
    import random as rnd
    from replicated_register import CausalReplica, causal_violations, make_conversation
    for cseed in range(5):
        conv = make_conversation(cseed, n_msgs=10)
        naive_total = 0
        for seed in range(30):
            order = conv[:]
            rnd.Random(seed).shuffle(order)
            naive, causal = CausalReplica(False), CausalReplica(True)
            for m in order:
                naive.receive(m); causal.receive(m)
            assert causal_violations(causal.visible, conv) == 0
            assert len(causal.visible) == len(conv) and not causal.buffer
            naive_total += causal_violations(naive.visible, conv)
        assert naive_total > 0
    # arrival in causal order is shown unchanged
    r = CausalReplica(True)
    for m in conv:
        r.receive(m)
    assert [m.text for m in r.visible] == [m.text for m in conv]


def test_odd_even_ids_invert_causality():
    from replicated_register import odd_even_ids
    r = odd_even_ids(seed=0, steps=200)
    assert r["inversions"] > 0 and r["inversions"] <= r["cross_node"] <= 200
    assert all(c % 2 == k for c, k in ((r["counters"]["A"], 1), (r["counters"]["B"], 0)))
    assert odd_even_ids(0, 200, fast_share=1.0)["inversions"] == 0       # one node: ids follow causality


def test_blocking_grows_in_proportion_to_outage():
    from math import comb
    from two_phase_commit import blocked_during_outage
    p = 1 - comb(90, 2) / comb(100, 2)
    for ticks in (200, 800):
        r = blocked_during_outage(ticks, 5, 100, 10, 2, seed=4)
        assert abs(r["blocked"] / ticks - 5 * p) < 0.2
    short, long = blocked_during_outage(100, seed=1)["blocked"], blocked_during_outage(800, seed=1)["blocked"]
    assert 5 < long / short < 11
    assert blocked_during_outage(300, locked_rows=0)["blocked"] == 0


def test_leader_election_one_leader_and_failover():
    import random as rnd
    from coordination_sim import CoordinationService, LeaderElection
    r = rnd.Random(0)
    svc = CoordinationService(session_timeout=5)
    cands, now = [], 0.0
    for step in range(120):
        now += 1
        if r.random() < 0.3 and len(cands) < 8:
            s = svc.open_session(now)
            cands.append((s, LeaderElection(svc, s, f"c{step}")))
        for s, c in cands:
            if s in svc.sessions and r.random() < 0.85:      # some members go quiet and get expired
                svc.heartbeat(s, now)
        svc.tick(now)
        holders = [c for s, c in cands if c.holds_leadership()]
        live = [c for s, c in cands if s in svc.sessions]
        assert len(holders) <= 1
        if live:
            assert len(holders) == 1 and holders[0] is min(live, key=lambda c: c.path)
    tokens = [c.token for s, c in cands if s in svc.sessions]
    assert tokens == sorted(tokens)


def test_leadership_moves_when_leader_session_expires_and_old_leader_is_stale():
    from coordination_sim import CoordinationService, LeaderElection
    svc = CoordinationService(session_timeout=10)
    a, b = svc.open_session(0), svc.open_session(0)
    ea, eb = LeaderElection(svc, a, "a"), LeaderElection(svc, b, "b")
    assert ea.holds_leadership() and not eb.holds_leadership() and not eb.is_leader
    svc.heartbeat(b, 9)
    assert svc.tick(11) == [a]
    assert eb.is_leader and eb.holds_leadership()
    assert ea.is_leader and not ea.holds_leadership()          # a stale belief
    assert eb.token > ea.token


def test_discovery_drops_dead_workers_and_assignment_rebalances():
    from coordination_sim import CoordinationService, assign_partitions, discover, register_worker
    svc = CoordinationService(session_timeout=10)
    sess = {w: svc.open_session(0) for w in ("w1", "w2", "w3")}
    for w, s in sess.items():
        register_worker(svc, s, w, f"host-{w}")
    assert discover(svc) == {"w1": "host-w1", "w2": "host-w2", "w3": "host-w3"}
    plan = assign_partitions(svc, 8)
    assert sorted(p for ps in plan.values() for p in ps) == list(range(8)) and max(map(len, plan.values())) == 3
    watched = []
    svc.watch_children("/workers", lambda path, ev: watched.append(ev))
    svc.heartbeat(sess["w1"], 8); svc.heartbeat(sess["w3"], 8)
    svc.tick(12)
    assert watched == ["children"] and sorted(discover(svc)) == ["w1", "w3"]
    plan2 = assign_partitions(svc, 8)
    assert set(plan2) == {"w1", "w3"} and sorted(p for ps in plan2.values() for p in ps) == list(range(8))
    assert svc.get("/assignment").data.startswith("w1=")


def test_watches_are_one_shot_and_sequential_nodes_count_up():
    from coordination_sim import CoordinationService
    svc = CoordinationService()
    s = svc.open_session(0)
    fired = []
    p1 = svc.create("/q/item-", "x", ephemeral_session=s, sequential=True)
    p2 = svc.create("/q/item-", "y", ephemeral_session=s, sequential=True)
    assert (p1, p2) == ("/q/item-0000000001", "/q/item-0000000002")
    svc.watch(p1, lambda path, ev: fired.append(ev))
    svc.set(p1, "z"); svc.set(p1, "w")
    assert fired == ["changed"]                              # the second change does not fire again
    with pytest.raises(FileExistsError):
        svc.create(p2)
    with pytest.raises(KeyError):
        svc.create("/q/other", ephemeral_session=99)


def test_wakeups_on_leader_death_is_one():
    from consensus_solutions import wakeups_on_leader_death
    assert [wakeups_on_leader_death(n) for n in (3, 10, 50)] == [1, 1, 1]
