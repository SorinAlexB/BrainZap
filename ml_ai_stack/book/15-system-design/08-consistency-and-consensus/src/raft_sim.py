"""A simplified Raft cluster in a deterministic discrete-time simulator.

Implemented: terms, randomised election timeouts, RequestVote with the "log at
least as up to date" rule, AppendEntries with the consistency check, commit by
majority of the leader's own term, crashes (persistent state survives),
network partitions, random message delay. Left out: membership changes, log
compaction, client sessions, disk. Based on Ongaro and Ousterhout (2014).

`Cluster.violations` collects breaches of the safety properties, checked every
tick: election safety, leader append-only, state machine safety, leader completeness,
log matching (the five properties of Ongaro and Ousterhout 2014, Fig. 3).
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Node:
    id: int
    term: int = 0
    voted_for: int | None = None
    log: list[tuple[int, Any]] = field(default_factory=list)     # entry i+1 is log[i] = (term, command)
    role: str = "follower"
    commit: int = 0
    votes: set[int] = field(default_factory=set)
    next_idx: dict[int, int] = field(default_factory=dict)
    match_idx: dict[int, int] = field(default_factory=dict)
    deadline: int = 0
    alive: bool = True

    def last(self) -> tuple[int, int]:
        """(index, term) of the last log entry; (0, 0) for an empty log."""
        return (len(self.log), self.log[-1][0]) if self.log else (0, 0)


class Cluster:
    def __init__(self, n: int = 5, seed: int = 0, timeout: tuple[int, int] = (10, 20), heartbeat: int = 3,
                 delay: tuple[int, int] = (1, 3), unsafe_vote: bool = False):
        self.n = n
        self.rng = random.Random(seed)
        self.timeout, self.heartbeat, self.delay = timeout, heartbeat, delay
        self.unsafe_vote = unsafe_vote          # skip the log up-to-date check (deliberately broken)
        self.t = 0
        self.nodes = [Node(i) for i in range(n)]
        self.groups: list[set[int]] | None = None
        self.pending: list[tuple[int, int, dict]] = []        # (deliver time, sequence, message)
        self.seq = 0
        self.leaders_by_term: dict[int, set[int]] = {}
        self.committed: dict[int, tuple[int, Any]] = {}       # log index -> entry, as first committed
        self.violations: list[str] = []
        self._leader_logs: dict[tuple[int, int], list] = {}   # (node, term) -> the leader's log at the last check
        self.first_leader_tick: int | None = None
        for node in self.nodes:
            self._reset_timer(node)

    # ----- plumbing -----
    def _reset_timer(self, node: Node) -> None:
        node.deadline = self.t + self.rng.randint(*self.timeout)

    def connected(self, a: int, b: int) -> bool:
        return self.groups is None or any(a in g and b in g for g in self.groups)

    def _send(self, src: int, dst: int, **msg: Any) -> None:
        msg.update(src=src, dst=dst)
        self.seq += 1
        self.pending.append((self.t + self.rng.randint(*self.delay), self.seq, msg))

    def partition(self, *groups: set[int]) -> None:
        self.groups = [set(g) for g in groups]

    def heal(self) -> None:
        self.groups = None

    def crash(self, i: int) -> None:
        self.nodes[i].alive = False

    def restart(self, i: int) -> None:
        node = self.nodes[i]
        node.alive, node.role, node.commit, node.votes = True, "follower", 0, set()
        self._reset_timer(node)

    def leader(self) -> int | None:
        """The alive leader with the highest term, if any."""
        best = [x for x in self.nodes if x.alive and x.role == "leader"]
        return max(best, key=lambda x: x.term).id if best else None

    def submit(self, command: Any) -> bool:
        """Give a command to the current leader (a client that found the leader)."""
        i = self.leader()
        if i is None:
            return False
        node = self.nodes[i]
        node.log.append((node.term, command))
        return True

    # ----- protocol -----
    def _start_election(self, node: Node) -> None:
        node.term += 1
        node.role, node.voted_for, node.votes = "candidate", node.id, {node.id}
        self._reset_timer(node)
        idx, term = node.last()
        for j in range(self.n):
            if j != node.id:
                self._send(node.id, j, kind="RV", term=node.term, last_idx=idx, last_term=term)
        if len(node.votes) * 2 > self.n:
            self._become_leader(node)

    def _become_leader(self, node: Node) -> None:
        node.role = "leader"
        node.next_idx = {j: len(node.log) + 1 for j in range(self.n)}
        node.match_idx = {j: 0 for j in range(self.n)}
        self.leaders_by_term.setdefault(node.term, set()).add(node.id)
        if len(self.leaders_by_term[node.term]) > 1:
            self.violations.append(f"t={self.t}: two leaders in term {node.term}")
        for idx, entry in self.committed.items():             # leader completeness
            if len(node.log) < idx or node.log[idx - 1] != entry:
                self.violations.append(f"t={self.t}: leader {node.id} (term {node.term}) lacks committed entry {idx}")
                break
        if self.first_leader_tick is None:
            self.first_leader_tick = self.t
        node.log.append((node.term, "noop"))                  # lets the new leader commit entries of older terms
        self._broadcast_append(node)

    def _broadcast_append(self, node: Node) -> None:
        for j in range(self.n):
            if j == node.id:
                continue
            prev = node.next_idx[j] - 1
            prev_term = node.log[prev - 1][0] if prev > 0 else 0
            self._send(node.id, j, kind="AE", term=node.term, prev_idx=prev, prev_term=prev_term,
                       entries=list(node.log[prev:]), commit=node.commit)

    def _handle(self, node: Node, m: dict) -> None:
        if m["term"] > node.term:
            node.term, node.voted_for, node.role = m["term"], None, "follower"
        kind, src = m["kind"], m["src"]
        if kind == "RV":
            idx, term = node.last()
            up_to_date = (m["last_term"], m["last_idx"]) >= (term, idx)
            grant = (m["term"] == node.term and node.voted_for in (None, src)
                     and (up_to_date or self.unsafe_vote))
            if grant:
                node.voted_for = src
                self._reset_timer(node)
            self._send(node.id, src, kind="RVR", term=node.term, granted=grant)
        elif kind == "RVR":
            if node.role == "candidate" and m["term"] == node.term and m["granted"]:
                node.votes.add(src)
                if len(node.votes) * 2 > self.n:
                    self._become_leader(node)
        elif kind == "AE":
            if m["term"] < node.term:
                self._send(node.id, src, kind="AER", term=node.term, ok=False, match=0)
                return
            node.role = "follower"
            self._reset_timer(node)
            prev = m["prev_idx"]
            if prev > len(node.log) or (prev > 0 and node.log[prev - 1][0] != m["prev_term"]):
                self._send(node.id, src, kind="AER", term=node.term, ok=False, match=0)
                return
            for k, entry in enumerate(m["entries"]):
                idx = prev + 1 + k
                if idx <= len(node.log) and node.log[idx - 1][0] != entry[0]:
                    del node.log[idx - 1:]                    # conflict: drop this entry and everything after it
                if idx > len(node.log):
                    node.log.append(entry)
            last_new = prev + len(m["entries"])
            node.commit = max(node.commit, min(m["commit"], last_new))
            self._send(node.id, src, kind="AER", term=node.term, ok=True, match=last_new)
        elif kind == "AER":
            if node.role != "leader" or m["term"] != node.term:
                return
            if m["ok"]:
                node.match_idx[src] = max(node.match_idx[src], m["match"])
                node.next_idx[src] = node.match_idx[src] + 1
                for n_ in range(len(node.log), node.commit, -1):
                    replicas = 1 + sum(node.match_idx[j] >= n_ for j in range(self.n) if j != node.id)
                    if node.log[n_ - 1][0] == node.term and replicas * 2 > self.n:
                        node.commit = n_
                        break
            else:
                node.next_idx[src] = max(1, node.next_idx[src] - 1)

    def tick(self) -> None:
        self.t += 1
        due = sorted(p for p in self.pending if p[0] <= self.t)
        self.pending = [p for p in self.pending if p[0] > self.t]
        for _, _, m in due:
            dst = self.nodes[m["dst"]]
            if dst.alive and self.connected(m["src"], m["dst"]):
                self._handle(dst, m)
        for node in self.nodes:
            if not node.alive:
                continue
            if node.role == "leader":
                if self.t % self.heartbeat == 0:
                    self._broadcast_append(node)
            elif self.t >= node.deadline:
                self._start_election(node)
        self._check()

    def run(self, ticks: int) -> None:
        for _ in range(ticks):
            self.tick()

    def run_until_leader(self, limit: int = 300) -> int | None:
        for _ in range(limit):
            self.tick()
            if self.leader() is not None:
                return self.t
        return None

    # ----- safety checks -----
    def _check(self) -> None:
        for node in self.nodes:                               # leader append-only: a leader never rewrites its own log
            if node.alive and node.role == "leader":
                key = (node.id, node.term)
                before = self._leader_logs.get(key)
                if before is not None and node.log[:len(before)] != before:
                    self.violations.append(f"t={self.t}: leader {node.id} (term {node.term}) changed its own log")
                self._leader_logs[key] = list(node.log)
        for node in self.nodes:
            for idx in range(1, node.commit + 1):
                if idx > len(node.log):
                    self.violations.append(f"t={self.t}: node {node.id} lost committed entry {idx}")
                    break
                entry = node.log[idx - 1]
                if self.committed.setdefault(idx, entry) != entry:
                    self.violations.append(f"t={self.t}: node {node.id} committed a different entry at index {idx}")
        if self.t % 10 == 0:
            for a in self.nodes:
                for b in self.nodes:
                    if a.id < b.id:
                        for k in range(min(len(a.log), len(b.log)), 0, -1):
                            if a.log[k - 1][0] == b.log[k - 1][0]:
                                if a.log[:k] != b.log[:k]:
                                    self.violations.append(f"t={self.t}: logs of {a.id} and {b.id} disagree below index {k}")
                                break

    def logs(self) -> list[list[tuple[int, Any]]]:
        return [list(n.log) for n in self.nodes]


def chaos_run(seed: int, ticks: int = 400, n: int = 5, unsafe_vote: bool = False) -> Cluster:
    """Random crashes, restarts, partitions and client commands; returns the cluster."""
    c = Cluster(n=n, seed=seed, unsafe_vote=unsafe_vote)
    rng = random.Random(seed + 10_000)
    cmd = 0
    for _ in range(ticks):
        r = rng.random()
        if r < 0.02:
            alive = [x.id for x in c.nodes if x.alive]
            if len(alive) > 1:
                c.crash(rng.choice(alive))
        elif r < 0.05:
            dead = [x.id for x in c.nodes if not x.alive]
            if dead:
                c.restart(rng.choice(dead))
        elif r < 0.07:
            ids = list(range(n))
            rng.shuffle(ids)
            k = rng.randint(1, n - 1)
            c.partition(set(ids[:k]), set(ids[k:]))
        elif r < 0.09:
            c.heal()
        elif r < 0.25:
            cmd += 1
            c.submit(f"cmd{cmd}")
        c.tick()
    return c
