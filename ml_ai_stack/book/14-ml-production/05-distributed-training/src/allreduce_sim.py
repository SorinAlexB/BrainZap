"""Data parallelism and all-reduce, simulated in one process (chapter 14.5).

A "worker" here is just a list entry. Nothing is sent over a network; the point is to count
what would be sent and to show that the arithmetic gives the same answer as one big batch.
"""
from __future__ import annotations

import copy
from typing import Callable

import numpy as np
import torch


def flat_grad(model: torch.nn.Module, X: torch.Tensor, y: torch.Tensor,
              loss_fn: Callable = torch.nn.functional.mse_loss) -> torch.Tensor:
    """Gradient of loss_fn(model(X), y) with respect to all parameters, as one flat vector."""
    model.zero_grad()
    loss_fn(model(X), y).backward()
    return torch.cat([p.grad.reshape(-1) for p in model.parameters()]).clone()


def shard(X: torch.Tensor, y: torch.Tensor, k: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Split a batch into k contiguous shards (sizes differ by at most one)."""
    idx = np.array_split(np.arange(len(X)), k)
    return [(X[i], y[i]) for i in idx]


def data_parallel_grad(model: torch.nn.Module, X: torch.Tensor, y: torch.Tensor, k: int,
                       weighted: bool = True) -> torch.Tensor:
    """Gradient a k-worker data-parallel step would use after the all-reduce.

    Each worker computes the mean-loss gradient on its shard. With weighted=True the
    workers' gradients are combined as sum(n_i * g_i) / sum(n_i), which equals the
    full-batch mean-loss gradient even when shards have different sizes. weighted=False
    is the plain average of g_i, correct only when all shards are the same size.
    """
    grads, sizes = [], []
    for Xs, ys in shard(X, y, k):
        grads.append(flat_grad(model, Xs, ys))
        sizes.append(len(Xs))
    w = torch.tensor(sizes, dtype=grads[0].dtype)
    if not weighted:
        w = torch.ones_like(w)
    return (torch.stack(grads) * w[:, None]).sum(0) / w.sum()


def sgd_apply(model: torch.nn.Module, grad: torch.Tensor, lr: float) -> None:
    """In-place SGD step from a flat gradient vector."""
    i = 0
    with torch.no_grad():
        for p in model.parameters():
            n = p.numel()
            p -= lr * grad[i:i + n].view_as(p)
            i += n


def ring_allreduce(vectors: list[np.ndarray]) -> tuple[list[np.ndarray], dict[str, float]]:
    """Ring all-reduce (sum) over P workers, each holding one vector of equal length.

    Phase 1, reduce-scatter: split every vector into P chunks. In step s, worker p sends
    chunk (p - s) mod P to worker p + 1, which adds it to its own copy. After P - 1 steps,
    worker p holds the fully summed chunk (p + 1) mod P.
    Phase 2, all-gather: in step s, worker p sends chunk (p + 1 - s) mod P to worker p + 1,
    which overwrites its copy. After P - 1 more steps every worker has every summed chunk.

    Returns the P result vectors and statistics: elements sent per worker, steps taken.
    """
    P = len(vectors)
    work = [np.array_split(v.astype(np.float64).copy(), P) for v in vectors]
    sent = [0] * P
    for s in range(P - 1):                                   # reduce-scatter
        msgs = [(p, (p - s) % P, work[p][(p - s) % P].copy()) for p in range(P)]
        for p, c, data in msgs:
            work[(p + 1) % P][c] += data
            sent[p] += data.size
    for s in range(P - 1):                                   # all-gather
        msgs = [(p, (p + 1 - s) % P, work[p][(p + 1 - s) % P].copy()) for p in range(P)]
        for p, c, data in msgs:
            work[(p + 1) % P][c] = data
            sent[p] += data.size
    out = [np.concatenate(w) for w in work]
    n = len(vectors[0])
    return out, {"workers": P, "steps": 2 * (P - 1), "max_sent_per_worker": max(sent),
                 "min_sent_per_worker": min(sent), "formula": 2 * (P - 1) / P * n}


def allreduce_time(n_bytes: float, workers: int, bandwidth: float, latency: float = 0.0) -> float:
    """Ring all-reduce time: 2(P-1) latency terms plus 2(P-1)/P * N / bandwidth."""
    P = workers
    return 2 * (P - 1) * latency + 2 * (P - 1) / P * n_bytes / bandwidth


def naive_allreduce_time(n_bytes: float, workers: int, bandwidth: float) -> float:
    """Everyone sends N to one root, which sums and sends N back to everyone (root link is the bottleneck)."""
    return 2 * (workers - 1) * n_bytes / bandwidth
