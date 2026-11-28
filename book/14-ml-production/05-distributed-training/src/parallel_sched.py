"""Pipeline schedules and tensor-parallel layers (chapter 14.5)."""
from __future__ import annotations

import numpy as np


def bubble_fraction(stages: int, microbatches: int) -> float:
    """Idle fraction of a GPipe-style pipeline when every stage takes the same time: (p-1)/(m+p-1)."""
    return (stages - 1) / (microbatches + stages - 1)


def _order(schedule: str, p: int, m: int, s: int) -> list[tuple[str, int]]:
    """Operation order of stage s. 'gpipe': all forwards, then all backwards.
    '1f1b': a warm-up of forwards, then alternate one forward and one backward."""
    if schedule == "gpipe":
        return [("F", i) for i in range(m)] + [("B", i) for i in range(m)]
    warm = min(p - s - 1, m)
    ops = [("F", i) for i in range(warm)]
    f, b = warm, 0
    while f < m:
        ops += [("F", f), ("B", b)]
        f += 1
        b += 1
    ops += [("B", i) for i in range(b, m)]
    return ops


def simulate_pipeline(p: int, m: int, schedule: str = "gpipe", t_fwd: float = 1.0,
                      t_bwd: float = 1.0) -> dict:
    """Event simulation of p stages and m microbatches.

    F(i) on stage s needs F(i) on stage s-1; B(i) on stage s needs B(i) on stage s+1 and
    its own F(i). A stage runs its operations in the order given by the schedule.
    Returns makespan, bubble fraction (idle share of total stage time) and, per stage, the
    peak number of microbatches whose forward is done but backward is not (stored activations).
    """
    end: dict[tuple[str, int, int], float] = {}
    free = [0.0] * p
    orders = [_order(schedule, p, m, s) for s in range(p)]
    pos = [0] * p
    remaining = sum(len(o) for o in orders)
    timeline: list[list[tuple[str, int, float, float]]] = [[] for _ in range(p)]
    while remaining:
        progressed = False
        for s in range(p):
            if pos[s] == len(orders[s]):
                continue
            kind, i = orders[s][pos[s]]
            if kind == "F":
                dep = end.get(("F", i, s - 1), 0.0) if s > 0 else 0.0
                ready = (s == 0) or ("F", i, s - 1) in end
                dur = t_fwd
            else:
                ready = ("F", i, s) in end and (s == p - 1 or ("B", i, s + 1) in end)
                dep = max(end.get(("F", i, s), 0.0), end.get(("B", i, s + 1), 0.0) if s < p - 1 else 0.0)
                dur = t_bwd
            if not ready:
                continue
            start = max(free[s], dep)
            end[(kind, i, s)] = start + dur
            free[s] = start + dur
            timeline[s].append((kind, i, start, start + dur))
            pos[s] += 1
            remaining -= 1
            progressed = True
        if not progressed:
            raise RuntimeError("deadlock: schedule violates dependencies")
    makespan = max(free)
    busy = m * (t_fwd + t_bwd)
    peaks = []
    for s in range(p):
        live = peak = 0
        for kind, _, _, _ in timeline[s]:
            live += 1 if kind == "F" else -1
            peak = max(peak, live)
        peaks.append(peak)
    return {"makespan": makespan, "bubble": 1 - busy / makespan, "peak_activations": peaks,
            "timeline": timeline}


def gelu(x: np.ndarray) -> np.ndarray:
    """tanh approximation of GELU."""
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))


def mlp_reference(X: np.ndarray, A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """The transformer MLP block without biases: gelu(X A) B."""
    return gelu(X @ A) @ B


def mlp_tensor_parallel(X: np.ndarray, A: np.ndarray, B: np.ndarray, ranks: int) -> np.ndarray:
    """Megatron-style tensor parallel MLP.

    A (d x h) is split by columns, B (h x d) by rows. Rank r computes gelu(X A_r) B_r, a
    partial result of the full output shape. The only communication is one all-reduce (sum)
    of these partial outputs. GELU is applied per column, so it needs no communication.
    """
    A_parts = np.array_split(A, ranks, axis=1)
    B_parts = np.array_split(B, ranks, axis=0)
    partials = [gelu(X @ Ar) @ Br for Ar, Br in zip(A_parts, B_parts)]
    return np.sum(partials, axis=0)           # the all-reduce


def mlp_wrong_split(X: np.ndarray, A: np.ndarray, B: np.ndarray, ranks: int) -> np.ndarray:
    """A deliberately wrong split, to show why A is split by columns.

    Here A is split by rows (and X by columns), so each rank holds only a partial
    pre-activation X_r A_r. Applying GELU to each partial and summing is not the same as
    applying GELU to the sum, because GELU is not linear.
    """
    A_parts = np.array_split(A, ranks, axis=0)
    X_parts = np.array_split(X, ranks, axis=1)
    return sum(gelu(Xr @ Ar) for Xr, Ar in zip(X_parts, A_parts)) @ B
