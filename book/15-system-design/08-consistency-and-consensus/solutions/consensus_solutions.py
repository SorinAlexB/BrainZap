"""Reference solutions for the chapter 15.8 exercises.

Exercise 1 (written part). Linearizable implies sequentially consistent
implies "any order", so the strongest model is the first one that accepts the
history. A history that fails even the any-order check contains a read of a
value nobody could have written.

Exercise 2 (written part). Only the all-yes votes can block: if anyone voted
no, that participant aborted and everyone learns it; if the coordinator died
before asking, nobody has promised anything. The blocking case needs every
participant to have promised and nobody to know the decision.

Exercise 3 (written part). Delta debugging by greedy deletion gives a locally
minimal failing history: removing any single remaining operation makes it
linearizable (or leaves nothing to check).

Exercise 4 (written part). Randomised timeouts make it unlikely that two nodes
time out in the same few ticks, so one candidate usually collects a majority
before anyone else starts. A wider range spreads the timeouts further apart.

Exercise 5 (written part). An entry stored on a majority is in the log of at
least one node of any majority that later votes, and the vote rule only elects
a candidate whose log is at least as up to date, so the entry survives. An entry
only on a cut-off leader is overwritten when that leader rejoins a newer term.
"""
from __future__ import annotations

import itertools

from linearizability_check import Op, check
from coordination_sim import CoordinationService, LeaderElection
from raft_sim import Cluster
from two_phase_commit import CRASH_POINTS, cooperative_termination, run_two_phase_commit


def strongest_model(history: list[Op], initial=None) -> str:
    """'linearizable', 'sequential', 'any_order' or 'none': the strongest model the history satisfies."""
    for mode in ("linearizable", "sequential", "any_order"):
        if check(history, initial, mode) is not None:
            return mode
    return "none"


def blocking_cases(n_participants: int = 3) -> list[tuple[tuple[bool, ...], str | None, int | None]]:
    """All (votes, crash point, decision_reaches) for which participants cannot decide alone."""
    names = [f"p{i}" for i in range(n_participants)]
    found = []
    for votes in itertools.product([True, False], repeat=n_participants):
        for crash in CRASH_POINTS:
            reaches = range(n_participants + 1) if crash == "after_decision" else [None]
            for reach in reaches:
                out = run_two_phase_commit(dict(zip(names, votes)), crash, reach)
                decision, _ = cooperative_termination(out.states)
                if any(s == "prepared" for s in out.states.values()) and decision is None:
                    found.append((votes, crash, reach))
    return found


def minimal_failing_history(history: list[Op], initial=None) -> list[Op]:
    """Greedily delete operations while the history stays non-linearizable."""
    if check(history, initial) is not None:
        raise ValueError("history is linearizable")
    current = list(history)
    changed = True
    while changed:
        changed = False
        for i in range(len(current)):
            smaller = current[:i] + current[i + 1:]
            if check(smaller, initial) is None:
                current, changed = smaller, True
                break
    return current


def split_vote_rate(timeout: tuple[int, int], seeds: range, ticks: int = 120) -> float:
    """Fraction of elections (terms that started) that produced no leader, over all seeds."""
    started = led = 0
    for s in seeds:
        c = Cluster(seed=s, timeout=timeout)
        c.run(ticks)
        top = max(n.term for n in c.nodes)
        started += top
        led += len(c.leaders_by_term)
    return 1 - led / started


def committed_entry_survives(seed: int) -> bool:
    """Commit an entry, crash the leader, and check the next leader still has it."""
    c = Cluster(seed=seed)
    c.run_until_leader()
    c.submit("A")
    c.run(40)
    old = c.leader()
    assert c.nodes[old].commit >= 2
    c.crash(old)
    c.run(80)
    new = c.leader()
    return new is not None and new != old and ("A" in [e[1] for e in c.nodes[new].log])


def minority_entry_vanishes(seed: int) -> bool:
    """Cut the leader off alone, let it accept an entry it cannot commit, heal, and check the entry is gone."""
    c = Cluster(seed=seed)
    c.run_until_leader()
    old = c.leader()
    others = set(range(c.n)) - {old}
    c.partition({old}, others)
    c.submit("B")                       # goes to the isolated old leader
    c.run(100)
    c.heal()
    c.run(100)
    return all("B" not in [e[1] for e in node.log] for node in c.nodes) and not c.violations


# Exercise 6 (written part). Each candidate watches only its predecessor, so when the leader's node
# disappears exactly one candidate (the next in line) is woken. If all candidates watched the leader's
# node, every one of n would wake up and re-read the children: the "herd effect", n reads instead of 1.
def wakeups_on_leader_death(n_candidates: int) -> int:
    """Number of candidates whose watch fires when the leader's session expires."""
    woken = []

    class Counting(LeaderElection):
        def _check(self, *args):
            if args:
                woken.append(self.name)
            super()._check(*args)

    svc = CoordinationService(session_timeout=10)
    sessions = [svc.open_session(0) for _ in range(n_candidates)]
    for i, s in enumerate(sessions):
        Counting(svc, s, f"node-{i}")
    for s in sessions[1:]:
        svc.heartbeat(s, 8)
    svc.tick(12)                      # only the leader's session is stale
    return len(woken)
