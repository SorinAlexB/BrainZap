"""Pregel-style bulk-synchronous graph processing (chapter 15.9). Each vertex
keeps a state; in every superstep it receives the messages sent to it in the
previous superstep, may update its state, sends messages along edges, and may
vote to halt. A halted vertex wakes up when a message arrives. The run ends
when every vertex has halted and no message is in flight."""
from __future__ import annotations

import copy
import math
from typing import Any, Callable

import networkx as nx

Compute = Callable[[Any, Any, list, int, nx.DiGraph], tuple[Any, list[tuple[Any, Any]], bool]]


def pregel(g: nx.DiGraph, compute: Compute, init_state: Callable[[Any], Any], max_supersteps: int = 100,
           checkpoint_every: int | None = None, fail_at: int | None = None) -> tuple[dict, dict]:
    """Run `compute(vertex, state, messages, superstep, graph)`, which returns
    (new state, [(target vertex, message), ...], vote_to_halt).

    checkpoint_every: save (states, inbox, active, superstep) every that many supersteps.
    fail_at: at the start of that superstep a worker "fails", all vertex state is lost
        and the run restarts from the latest checkpoint (once). The result must not change.
    Returns (states, stats) with stats['messages'] = messages sent in each superstep."""
    states = {v: init_state(v) for v in g}
    inbox: dict[Any, list] = {v: [] for v in g}
    active = set(g)
    messages_per_step: list[int] = []
    checkpoint = (copy.deepcopy(states), copy.deepcopy(inbox), set(active), 0, 0)
    failed = False
    recomputed = 0
    s = 0
    while s < max_supersteps and (active or any(inbox.values())):
        if fail_at is not None and s == fail_at and not failed:
            failed = True
            states, inbox, active, s_back, n_msgs = copy.deepcopy(checkpoint[0]), copy.deepcopy(checkpoint[1]), \
                set(checkpoint[2]), checkpoint[3], checkpoint[4]
            recomputed = s - s_back
            messages_per_step = messages_per_step[:n_msgs]
            s = s_back
            continue
        if checkpoint_every and s % checkpoint_every == 0 and s > 0:
            checkpoint = (copy.deepcopy(states), copy.deepcopy(inbox), set(active), s, len(messages_per_step))
        outbox: dict[Any, list] = {v: [] for v in g}
        sent = 0
        still_active = set()
        for v in g:
            if v in active or inbox[v]:
                new_state, out, halt = compute(v, states[v], inbox[v], s, g)
                states[v] = new_state
                for target, msg in out:
                    outbox[target].append(msg)
                    sent += 1
                if not halt:
                    still_active.add(v)
        inbox, active = outbox, still_active
        messages_per_step.append(sent)
        s += 1
    return states, {"messages": messages_per_step, "supersteps": len(messages_per_step), "recomputed": recomputed}


def sssp_program(source: Any) -> tuple[Compute, Callable[[Any], float]]:
    """Single-source shortest paths: the state is the best known distance."""
    def compute(v, dist, msgs, superstep, g):
        best = min([dist] + msgs)
        if v == source and superstep == 0:
            best = 0.0
        improved = best < dist or (v == source and superstep == 0)
        out = [(w, best + g[v][w]["weight"]) for w in g.successors(v)] if improved else []
        return best, out, True
    return compute, lambda v: math.inf


def pagerank_program(n_vertices: int, damping: float = 0.85, iterations: int = 100) -> tuple[Compute, Callable[[Any], float]]:
    """PageRank for a graph in which every vertex has an out-edge (no dangling mass)."""
    def compute(v, rank, msgs, superstep, g):
        if superstep > 0:
            rank = (1 - damping) / n_vertices + damping * sum(msgs)
        if superstep < iterations:
            deg = g.out_degree(v)
            return rank, [(w, rank / deg) for w in g.successors(v)], False
        return rank, [], True
    return compute, lambda v: 1.0 / n_vertices
