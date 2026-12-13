"""A linearizability checker for small histories of a single register.

A history is a list of operations, each with the time the client called it and
the time the response arrived. The checker searches for one total order of the
operations that (a) is a legal run of a register and (b) respects real time:
if operation a returned before operation b was called, a comes first.

The same search, with a weaker ordering rule, checks sequential consistency
(only each client's own order is kept) and "serializable" single-object
histories (no ordering rule at all). Comparing the three shows what the
real-time requirement adds.
"""
from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass
from typing import Any

INF = math.inf
MODES = ("linearizable", "sequential", "any_order")


@dataclass(frozen=True)
class Op:
    """One client operation on a register.

    kind "write": arg is the value written, result is ignored.
    kind "read":  result is the value the client saw.
    kind "cas":   arg is (expected, new), result is True if it succeeded.
    ret = INF means the client never got a response (a timeout or crash): the
    operation may or may not have taken effect, at any time after `call`.
    """
    client: str
    kind: str
    arg: Any
    result: Any
    call: float
    ret: float

    @property
    def pending(self) -> bool:
        return self.ret == INF


def write(client: str, value: Any, call: float, ret: float) -> Op:
    return Op(client, "write", value, None, call, ret)


def read(client: str, value: Any, call: float, ret: float) -> Op:
    return Op(client, "read", None, value, call, ret)


def cas(client: str, expected: Any, new: Any, ok: bool, call: float, ret: float) -> Op:
    return Op(client, "cas", (expected, new), ok, call, ret)


def apply_op(state: Any, op: Op) -> tuple[bool, Any]:
    """Run `op` against a register holding `state`.

    Returns (legal, new_state). `legal` is False when the recorded result
    cannot be produced from this state. A pending operation has no recorded
    result, so it is always legal.
    """
    if op.kind == "write":
        return True, op.arg
    if op.kind == "read":
        return (True, state) if op.pending or op.result == state else (False, state)
    if op.kind == "cas":
        expected, new = op.arg
        would_succeed = state == expected
        if op.pending:
            return (True, new) if would_succeed else (True, state)
        if op.result != would_succeed:
            return False, state
        return True, (new if would_succeed else state)
    raise ValueError(f"unknown operation kind {op.kind!r}")


def _must_precede(a: Op, b: Op, mode: str) -> bool:
    if mode == "linearizable":
        return a.ret < b.call
    if mode == "sequential":
        return a.client == b.client and a.ret < b.call
    if mode == "any_order":
        return False
    raise ValueError(f"mode must be one of {MODES}")


def check(history: list[Op], initial: Any = None, mode: str = "linearizable") -> list[Op] | None:
    """Return a witness order if the history satisfies `mode`, else None.

    Depth-first search over which operation goes next, with memoisation on
    (set of operations already placed, register value). Exponential in the
    worst case, fine for the dozen or so operations a human can read.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    ops = list(history)
    n = len(ops)
    before = [[j for j in range(n) if j != i and _must_precede(ops[j], ops[i], mode)] for i in range(n)]
    required = sum(1 << i for i, o in enumerate(ops) if not o.pending)
    failed: set[tuple[int, Any]] = set()

    def search(done: int, state: Any, order: list[int]) -> list[int] | None:
        if done & required == required:
            return order
        if (done, state) in failed:
            return None
        for i in range(n):
            if done >> i & 1:
                continue
            if any(not done >> j & 1 and not ops[j].pending for j in before[i]):
                continue            # a required operation that must come earlier is still unplaced
            legal, new_state = apply_op(state, ops[i])
            if not legal:
                continue
            found = search(done | 1 << i, new_state, order + [i])
            if found is not None:
                return found
        failed.add((done, state))
        return None

    found = search(0, initial, [])
    return None if found is None else [ops[i] for i in found]


def is_linearizable(history: list[Op], initial: Any = None) -> bool:
    return check(history, initial, "linearizable") is not None


def brute_force_check(history: list[Op], initial: Any = None, mode: str = "linearizable") -> bool:
    """Reference implementation: try every permutation of every subset that
    contains all completed operations. Only for histories of about 7 operations."""
    ops = list(history)
    done_ops = [o for o in ops if not o.pending]
    pend = [o for o in ops if o.pending]
    for k in range(len(pend) + 1):
        for chosen in itertools.combinations(pend, k):
            group = done_ops + list(chosen)
            for perm in itertools.permutations(group):
                if any(_must_precede(perm[j], perm[i], mode) for i in range(len(perm)) for j in range(i + 1, len(perm))):
                    continue
                state, ok = initial, True
                for o in perm:
                    ok, state = apply_op(state, o)
                    if not ok:
                        break
                if ok:
                    return True
    return False


def random_linearizable_history(rng: random.Random, n_ops: int = 6, clients: int = 3, values: int = 3) -> list[Op]:
    """Generate a history that is linearizable by construction.

    Pick a hidden order, run it on a real register, then give every operation a
    call before and a response after its hidden point in time.
    """
    state: Any = None
    ops: list[Op] = []
    for i in range(n_ops):
        point = float(i)
        client = f"c{rng.randrange(clients)}"
        call = point - rng.uniform(0.1, 2.5)
        ret = point + rng.uniform(0.1, 2.5)
        if rng.random() < 0.5:
            v = rng.randrange(values)
            ops.append(write(client, v, call, ret))
            state = v
        else:
            ops.append(read(client, state, call, ret))
    return ops


def corrupt_one_read(rng: random.Random, history: list[Op], values: int = 3) -> list[Op]:
    """Change the value returned by one read (if any); may or may not break the history."""
    reads = [i for i, o in enumerate(history) if o.kind == "read"]
    if not reads:
        return list(history)
    i = rng.choice(reads)
    o = history[i]
    new = rng.choice([v for v in [None, *range(values)] if v != o.result])
    out = list(history)
    out[i] = Op(o.client, o.kind, o.arg, new, o.call, o.ret)
    return out


def describe(history: list[Op]) -> str:
    """One line per operation, ordered by call time, for printing."""
    lines = []
    for o in sorted(history, key=lambda o: (o.call, o.ret)):
        what = {"write": f"write({o.arg})", "read": f"read() -> {o.result}",
                "cas": f"cas{o.arg} -> {o.result}"}[o.kind]
        end = "no response" if o.pending else f"{o.ret:g}"
        lines.append(f"  {o.client:<6} {o.call:>4g} .. {end:<11} {what}")
    return "\n".join(lines)
