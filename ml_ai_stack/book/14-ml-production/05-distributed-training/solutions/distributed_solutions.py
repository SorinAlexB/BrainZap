"""Reference solutions for the chapter 14.5 exercises.

Exercise 1 (written part). In a ring all-reduce each worker sends 2(P-1)/P * N bytes, which
tends to 2N as P grows: the per-worker traffic hardly depends on the number of workers,
which is why the ring scales. In the naive scheme the root receives (P-1)N and sends (P-1)N,
growing linearly with P, so its link is the bottleneck: time is about P/2 times worse.
"""
from __future__ import annotations

import math

import numpy as np

from sharding_mem import GB, model_state_bytes_per_param


def ring_bytes_per_worker(n_bytes: float, workers: int) -> float:
    """Exercise 1: bytes each worker sends in a ring all-reduce of an N-byte buffer."""
    return 2 * (workers - 1) / workers * n_bytes


def naive_root_bytes(n_bytes: float, workers: int) -> float:
    """Exercise 1: bytes the root's link carries in the send-to-root-then-broadcast scheme."""
    return 2 * (workers - 1) * n_bytes


def min_gpus_zero3(n_params: float, gpu_gb: float, other_gb: float = 0.0) -> int | None:
    """Exercise 2: fewest data-parallel ranks so that ZeRO-3 model state plus other_gb fits in a GPU.

    Model state is 16 bytes per parameter in total, divided by the number of ranks. Returns
    None if even infinitely many ranks cannot fit (other_gb alone is too large).
    """
    budget = gpu_gb - other_gb
    if budget <= 0:
        return None
    return max(1, math.ceil(n_params * model_state_bytes_per_param(0, 1) / GB / budget))


def microbatches_for_bubble(stages: int, target: float) -> int:
    """Exercise 3: smallest number of microbatches m with (p-1)/(m+p-1) <= target."""
    if not 0 < target < 1:
        raise ValueError("target must be in (0, 1)")
    if stages == 1:
        return 1
    return math.ceil((stages - 1) * (1 - target) / target)


def ring_all_gather(shards: list[np.ndarray]) -> tuple[list[np.ndarray], int]:
    """Exercise 4: ring all-gather. Worker p starts with shards[p]; afterwards every worker
    holds all shards concatenated in order. Returns (results, max elements sent by a worker).

    In step s (0 .. P-2), worker p sends the shard with index (p - s) mod P to worker p + 1.
    Each worker sends (P - 1) shards, so (P - 1)/P of the full buffer when shards are equal.
    """
    P = len(shards)
    have = [{p: shards[p].copy()} for p in range(P)]
    sent = [0] * P
    for s in range(P - 1):
        msgs = [(p, (p - s) % P, have[p][(p - s) % P].copy()) for p in range(P)]
        for p, idx, data in msgs:
            have[(p + 1) % P][idx] = data
            sent[p] += data.size
    return [np.concatenate([h[i] for i in range(P)]) for h in have], max(sent)


def scaling_efficiency(compute_s: float, grad_bytes: float, workers: int, bandwidth: float,
                       latency: float = 0.0, overlap: float = 0.0) -> float:
    """Exercise 5: compute_s / step_time for data parallel training.

    step_time = compute_s + (1 - overlap) * allreduce_time, where overlap in [0, 1] is the
    share of the all-reduce hidden under the backward pass.
    """
    comm = 2 * (workers - 1) * latency + 2 * (workers - 1) / workers * grad_bytes / bandwidth
    return compute_s / (compute_s + (1 - overlap) * comm)


# Numeric answers.
# Exercise 1: 1 GB, 64 workers: ring worker sends 2*63/64 GB = 1.97 GB; the naive root's link
#   carries 2*63 = 126 GB. The ring figure tends to 2 GB, the naive one grows linearly.
# Exercise 2: 70e9 * 16 B = 1120 GB; with 20 GB reserved, each GPU has 60 GB: 1120/60 = 18.67,
#   so 19 ranks. In practice use more: ZeRO-3's gather traffic and memory fragmentation, and
#   a bigger dp lowers per-GPU state so a larger micro-batch (better utilisation) fits.
# Exercise 3: (p-1)(1-t)/t = 7 * 0.95 / 0.05 = 133 micro-batches; with 4 examples each that is
#   a global batch of 532 per pipeline replica per step, which may be larger than you want to
#   train with: a trade-off between bubble, batch size and micro-batch efficiency.
# Exercise 5: all-reduce = 2*(63/64)*14e9/12.5e9 = 2.2 s, so without overlap efficiency is
#   0.5/(0.5+2.2) = 0.185; with 80 percent hidden: 0.5/(0.5+0.44) = 0.53. Communication
#   dominates: first improve bandwidth (faster network), reduce bytes (bf16 or compressed
#   gradients, or fewer data-parallel ranks via tensor/pipeline parallelism), or raise the
#   compute per step (larger micro-batch, gradient accumulation).


def checkpoint_plan(n, ratio):
    """Exercise 6. Peak with k segments = k + ceil(n / k) * ratio (inputs kept + one segment recomputed).
    For n = 48, ratio = 12: k = 24 gives 24 + 2 * 12 = 48 units (k = 23 gives 23 + 3 * 12 = 59),
    against 48 * 12 = 576 without checkpointing, 12 times less. Extra compute: one more forward pass,
    1 / 3 of a step (forward 1 + backward 2 becomes 1 + 1 + 2 = 4 units instead of 3)."""
    import math
    best = min(range(1, n + 1), key=lambda k: (k + math.ceil(n / k) * ratio, k))
    return best, best + math.ceil(n / best) * ratio


def cluster_efficiency(compute_s, grad_bytes, nodes, gpus_per_node, nvlink_gbs, nic_gbs, overlap=0.0):
    """Exercise 5, second part: the same ratio with the hierarchical all-reduce of Step 12.

    For 0.5 s of compute, 14 GB, 8 nodes of 8, 450 GB/s NVLink and 50 GB/s cards the all-reduce
    takes 0.116 s, so the efficiency is 0.81 with no overlap and 0.96 with 80 percent hidden.
    The 12.5 GB/s single-link case of the first part gave 0.19 and 0.53: both changes help, but
    using every card in parallel through a hierarchical collective is what makes the step
    compute-bound, and it costs no hardware."""
    from cluster_plan import hierarchical_allreduce_time
    comm = hierarchical_allreduce_time(grad_bytes, nodes, gpus_per_node, nvlink_gbs, nic_gbs)
    return compute_s / (compute_s + (1 - overlap) * comm)
