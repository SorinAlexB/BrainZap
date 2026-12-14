"""Activation checkpointing (recomputation) for chapter 14.5.

Training stores every activation the backward pass needs. Checkpointing keeps only the inputs of a few segments
and recomputes the rest during backward: about one extra forward pass of compute for much less stored memory.
"""
from __future__ import annotations

import math
from contextlib import contextmanager

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


class MLPBlock(nn.Module):
    """Pre-norm residual MLP: x + W2 gelu(W1 LN(x))."""

    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.fc1, self.fc2 = nn.Linear(d, hidden), nn.Linear(hidden, d)
        self.calls = 0                                       # forward executions, to count recomputation

    def forward(self, x):
        self.calls += 1
        return x + self.fc2(nn.functional.gelu(self.fc1(self.ln(x))))


class Stack(nn.Module):
    """n blocks. `segments` = 0 stores everything; k > 0 splits the blocks into k checkpointed segments
    (each segment's input is kept, its interior is recomputed in backward)."""

    def __init__(self, n_blocks: int, d: int = 64, hidden: int = 256, segments: int = 0):
        super().__init__()
        self.blocks = nn.ModuleList(MLPBlock(d, hidden) for _ in range(n_blocks))
        self.segments = segments

    def _run(self, lo: int, hi: int, x):
        for blk in self.blocks[lo:hi]:
            x = blk(x)
        return x

    def forward(self, x):
        n, k = len(self.blocks), self.segments
        if k <= 0:
            return self._run(0, n, x)
        size = math.ceil(n / k)
        for lo in range(0, n, size):
            x = checkpoint(self._run, lo, min(n, lo + size), x, use_reentrant=False)
        return x

    def forward_calls(self) -> int:
        return sum(b.calls for b in self.blocks)


@contextmanager
def count_saved(model: nn.Module):
    """Collect the tensors autograd saves for backward during the block. Parameters are excluded (they exist
    anyway) and each storage is counted once. Yields a dict filled on exit: {'tensors': int, 'bytes': int}."""
    param_ptrs = {p.data_ptr() for p in model.parameters()}
    seen: dict[int, int] = {}
    info = {"tensors": 0, "bytes": 0}

    def pack(t):
        if t.data_ptr() not in param_ptrs and t.data_ptr() not in seen:
            seen[t.data_ptr()] = t.numel() * t.element_size()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        yield info
    info["tensors"], info["bytes"] = len(seen), sum(seen.values())


def saved_after_forward(n_blocks: int, segments: int, batch: int = 32, d: int = 64, hidden: int = 256, seed: int = 0):
    """Tensors and bytes held for backward right after the forward pass of an n-block stack."""
    torch.manual_seed(seed)
    model = Stack(n_blocks, d, hidden, segments)
    x = torch.randn(batch, d, requires_grad=True)
    with count_saved(model) as info:
        y = model(x)
    return dict(info), y, model, x


def grads(model: Stack, x: torch.Tensor):
    """Parameter gradients (flattened) and the input gradient for loss = sum(model(x) ** 2)."""
    model.zero_grad()
    x = x.detach().clone().requires_grad_(True)
    (model(x) ** 2).sum().backward()
    return torch.cat([p.grad.flatten() for p in model.parameters()]), x.grad


def stored_units(n: int, k: int, interior: float = 1.0, boundary: float = 1.0) -> float:
    """Model of peak stored memory with k segments: k segment inputs of size `boundary` kept for the whole backward
    pass, plus one segment of ceil(n / k) layers of size `interior` each while it is recomputed.
    With interior = boundary = 1 this is k + n / k, minimal at k = sqrt(n)."""
    return k * boundary + math.ceil(n / k) * interior


def best_segments(n: int, interior: float = 1.0, boundary: float = 1.0) -> int:
    """The k minimising the model above: close to sqrt(n * interior / boundary)."""
    return min(range(1, n + 1), key=lambda k: (stored_units(n, k, interior, boundary), k))


def peak_estimate(n_blocks: int, segments: int, **kw) -> int:
    """Bytes held after the forward pass plus the bytes one segment saves while it is recomputed in backward."""
    held = saved_after_forward(n_blocks, segments, **kw)[0]["bytes"]
    seg = math.ceil(n_blocks / segments) if segments > 0 else 0
    inside = saved_after_forward(seg, 0, **kw)[0]["bytes"] if seg else 0
    return held + inside
