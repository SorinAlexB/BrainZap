"""Lamport clocks, vector clocks and total order broadcast.

`Process` runs both a Lamport clock and a vector clock, so one scripted
execution can be used to compare them. `simulate_total_order_broadcast`
implements the classic construction: every message carries a Lamport
timestamp, every receiver acknowledges, and a message is delivered once the
receiver has heard something later from every other node. All nodes then
deliver the same sequence.
"""
from __future__ import annotations

import heapq
import random
from dataclasses import dataclass, field


@dataclass
class Process:
    name: str
    names: list[str]
    lamport: int = 0
    vector: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.vector = {n: 0 for n in self.names}

    def local_event(self) -> tuple[int, dict[str, int]]:
        self.lamport += 1
        self.vector[self.name] += 1
        return self.lamport, dict(self.vector)

    def send(self) -> tuple[int, dict[str, int]]:
        """A send is a local event; its stamps travel with the message."""
        return self.local_event()

    def receive(self, stamp: tuple[int, dict[str, int]]) -> tuple[int, dict[str, int]]:
        lamport, vector = stamp
        self.lamport = max(self.lamport, lamport) + 1
        for k, v in vector.items():
            self.vector[k] = max(self.vector[k], v)
        self.vector[self.name] += 1
        return self.lamport, dict(self.vector)


def vector_before(a: dict[str, int], b: dict[str, int]) -> bool:
    """True if a happened before b: a <= b everywhere and a != b."""
    return all(a[k] <= b[k] for k in a) and a != b


def run_script(names: list[str], script: list[tuple]) -> dict[str, dict]:
    """Run a scripted execution and return {event label: {'proc', 'lamport', 'vector'}}.

    Script items: ("local", label, proc), ("send", label, proc, msg_id),
    ("recv", label, proc, msg_id).
    """
    procs = {n: Process(n, names) for n in names}
    in_flight: dict[str, tuple[int, dict[str, int]]] = {}
    events: dict[str, dict] = {}
    for item in script:
        kind, label, proc = item[0], item[1], item[2]
        p = procs[proc]
        if kind == "local":
            lam, vec = p.local_event()
        elif kind == "send":
            lam, vec = p.send()
            in_flight[item[3]] = (lam, vec)
        elif kind == "recv":
            lam, vec = p.receive(in_flight[item[3]])
        else:
            raise ValueError(kind)
        events[label] = {"proc": proc, "lamport": lam, "vector": vec}
    return events


def total_order(events: dict[str, dict]) -> list[str]:
    """Order events by (Lamport timestamp, process name): the Lamport total order."""
    return sorted(events, key=lambda e: (events[e]["lamport"], events[e]["proc"]))


@dataclass
class _Node:
    name: str
    clock: int = 0
    queue: list[tuple[int, str, str]] = field(default_factory=list)       # heap of (timestamp, sender, payload)
    last_seen: dict[str, tuple[int, str]] = field(default_factory=dict)   # latest stamp heard from each other node
    delivered: list[tuple[int, str, str]] = field(default_factory=list)


def simulate_total_order_broadcast(names: list[str], messages: dict[str, list[str]], seed: int = 0,
                                   max_delay: int = 6) -> dict[str, list[tuple[int, str, str]]]:
    """Every node broadcasts its payloads; returns each node's delivery sequence.

    The network delays each message randomly but keeps every pair of nodes in
    FIFO order (this construction needs it). Nobody crashes: a crashed node
    would stop everyone's deliveries, which is why real systems use consensus.
    """
    rng = random.Random(seed)
    nodes = {n: _Node(n, last_seen={m: (0, m) for m in names if m != n}) for n in names}
    events: list[tuple[float, int, str, str, tuple]] = []        # (time, seq, dst, src, packet)
    last_arrival: dict[tuple[str, str], float] = {}
    seq = 0

    def send(now: float, src: str, dst: str, packet: tuple) -> None:
        nonlocal seq
        t = max(now + rng.uniform(0.5, max_delay), last_arrival.get((src, dst), 0.0) + 1e-6)
        last_arrival[(src, dst)] = t
        heapq.heappush(events, (t, seq, dst, src, packet))
        seq += 1

    def try_deliver(node: _Node) -> None:
        while node.queue:
            ts, sender, payload = node.queue[0]
            if all(stamp > (ts, sender) for stamp in node.last_seen.values()):
                heapq.heappop(node.queue)
                node.delivered.append((ts, sender, payload))
            else:
                return

    # Every node broadcasts all of its payloads at distinct start times.
    for n in names:
        for k, payload in enumerate(messages.get(n, [])):
            start = rng.uniform(0, 10) + k
            node = nodes[n]
            node.clock += 1
            heapq.heappush(node.queue, (node.clock, n, payload))
            for m in names:
                if m != n:
                    send(start, n, m, ("msg", node.clock, payload))
    while events:
        now, _, dst, src, (kind, ts, payload) = heapq.heappop(events)
        node = nodes[dst]
        node.clock = max(node.clock, ts) + 1
        node.last_seen[src] = max(node.last_seen[src], (ts, src))
        if kind == "msg":
            heapq.heappush(node.queue, (ts, src, payload))
            for m in names:                       # acknowledge to everyone: carries our newer clock
                if m != dst:
                    send(now, dst, m, ("ack", node.clock, ""))
        try_deliver(node)
    return {n: nodes[n].delivered for n in names}
