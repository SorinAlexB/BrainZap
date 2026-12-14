"""Random expressions for testing an autograd engine against PyTorch (chapter 8.4).

A program is a list of instructions that combine earlier results. The same
program runs on scalar_autograd.Value objects or on torch tensors, because both
support + - * / ** and the methods exp, log, tanh, sigmoid and relu.
Every operation is guarded so values stay finite (no log of negatives, no
division by numbers near zero).
"""
from __future__ import annotations

import random
from typing import Any, Sequence

UNARY = ["tanh", "sigmoid", "relu", "exp_tanh", "log_sq", "square", "cube", "sqrt_sq", "neg"]
BINARY = ["add", "sub", "mul", "div_sq", "rsub_const", "scale"]


def random_program(n_inputs: int, n_ops: int, seed: int) -> list[tuple]:
    """A list of (op, i, j) instructions; i, j index earlier values."""
    rng = random.Random(seed)
    prog = []
    for k in range(n_ops):
        n_avail = n_inputs + k
        if rng.random() < 0.5:
            prog.append((rng.choice(UNARY), rng.randrange(n_avail), None))
        else:
            prog.append((rng.choice(BINARY), rng.randrange(n_avail), rng.randrange(n_avail)))
    return prog


def apply(op: str, a: Any, b: Any = None) -> Any:
    if op == "tanh":
        return a.tanh()
    if op == "sigmoid":
        return a.sigmoid()
    if op == "relu":
        return a.relu()
    if op == "exp_tanh":
        return a.tanh().exp()
    if op == "log_sq":
        return (a * a + 0.5).log()
    if op == "square":
        return a ** 2
    if op == "cube":
        return a ** 3 * 0.1
    if op == "sqrt_sq":
        return (a * a + 0.1) ** 0.5
    if op == "neg":
        return -a
    if op == "add":
        return a + b
    if op == "sub":
        return a - b
    if op == "mul":
        return a * b
    if op == "div_sq":
        return a / (b * b + 0.5)
    if op == "rsub_const":
        return 1.5 - a * b
    if op == "scale":
        return 0.7 * a + b * 0.3
    raise ValueError(op)


def run_program(prog: Sequence[tuple], inputs: Sequence[Any], squash: bool = True) -> Any:
    """Evaluate the program; the output is the sum of the last three values,
    passed through tanh (if squash) to keep it bounded."""
    vals = list(inputs)
    for op, i, j in prog:
        vals.append(apply(op, vals[i], None if j is None else vals[j]))
    out = vals[-1] + vals[-2] + vals[-3] if len(vals) >= 3 else vals[-1]
    return out.tanh() * 3.0 if squash else out
