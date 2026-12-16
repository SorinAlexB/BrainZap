"""Distributed training in practice: buckets, sharding strategies, long sequences, failures, scaling.

Each function is a small model of one decision a training engineer makes. Bandwidths are
in GB/s and sizes in bytes unless a name says otherwise.
"""
from __future__ import annotations

import math

from allreduce_sim import allreduce_time
from sharding_mem import GB


# ---------------------------------------------------------------- DDP gradient buckets
def ddp_step_time(layer_bytes: list[float], layer_bwd_s: list[float], bucket_bytes: float,
                  bw_gbs: float, latency_s: float, workers: int) -> float:
    """Backward pass plus bucketed gradient all-reduce, overlapped, on one communication stream.

    Layers finish backward in reverse order. Their gradients are packed into buckets; a bucket
    is all-reduced as soon as it is full (the last one when backward ends), and buckets are
    sent one after another. Returns the time at which the last all-reduce finishes.
    """
    t = 0.0
    comm_free = 0.0
    pending = 0.0
    for nbytes, dt in zip(reversed(layer_bytes), reversed(layer_bwd_s)):
        t += dt
        pending += nbytes
        if pending >= bucket_bytes:
            start = max(t, comm_free)
            comm_free = start + allreduce_time(pending, workers, bw_gbs * GB, latency_s)
            pending = 0.0
    if pending:
        start = max(t, comm_free)
        comm_free = start + allreduce_time(pending, workers, bw_gbs * GB, latency_s)
    return max(t, comm_free)


def accumulation_comm_share(comm_s: float, compute_s: float, accum: int, no_sync: bool) -> float:
    """Share of an optimizer step spent on unhidden gradient communication with `accum` micro-steps.

    Without no_sync every micro-step all-reduces; with it only the last one does.
    """
    syncs = 1 if no_sync else accum
    return syncs * comm_s / (accum * compute_s + syncs * comm_s)


# ---------------------------------------------------------------- sharding strategies
def sharding_strategy(n_params: float, nodes: int, gpus_per_node: int, nvlink_gbs: float,
                      nic_gbs: float, strategy: str) -> dict[str, float]:
    """Per-GPU model state (GB) and per-step communication time (s) for bf16 weights and gradients.

    ddp:    replicate everything; all-reduce gradients (hierarchically) over all GPUs.
    full:   FSDP / ZeRO-3 over all GPUs; all-gather weights in forward and again in backward,
            reduce-scatter gradients, every collective crossing the network.
    hybrid: HSDP; shard inside a node, replicate across nodes. Gathers and reduce-scatters stay
            on NVLink; only each GPU's 1/g gradient shard is all-reduced across nodes.
    """
    g, world = gpus_per_node, nodes * gpus_per_node
    w = 2 * n_params                                    # bf16 bytes of weights (and of gradients)
    gather = (world - 1) / world * w                    # bytes a GPU receives in one all-gather
    if strategy == "ddp":
        mem = 16 * n_params / GB
        comm = 2 * (g - 1) / g * w / (nvlink_gbs * GB) + allreduce_time(w / g, nodes, nic_gbs * GB)
    elif strategy == "full":
        mem = 16 * n_params / world / GB
        comm = 3 * gather / (nic_gbs * GB)              # 2 all-gathers + 1 reduce-scatter
    elif strategy == "hybrid":
        mem = 16 * n_params / g / GB
        local = (g - 1) / g * w
        comm = 3 * local / (nvlink_gbs * GB) + allreduce_time(w / g, nodes, nic_gbs * GB)
    else:
        raise ValueError(f"unknown strategy {strategy!r}")
    return {"state_gb": mem, "comm_s": comm}


# ---------------------------------------------------------------- long sequences
def activation_gb_per_layer(seq: int, batch: int, hidden: int, tp: int, sequence_parallel: bool) -> float:
    """Activation memory of one transformer layer (bf16, flash attention, no recomputation).

    Following Korthikanti et al. (2022): about 34*s*b*h bytes in all, of which 24*s*b*h are split
    by tensor parallelism; the remaining 10*s*b*h (layer norms, dropout, residual inputs) are
    split only when sequence parallelism shards them along the sequence.
    """
    sbh = seq * batch * hidden
    return (34 * sbh / tp if sequence_parallel else (10 + 24 / tp) * sbh) / GB


def context_parallel_bytes(seq: int, batch: int, hidden: int, kv_hidden: int, degree: int,
                           method: str) -> float:
    """Bytes one GPU sends per layer in the forward pass when a sequence is split over `degree` GPUs.

    ulysses: all-to-all q, k, v before attention and the output after it, so each GPU holds all
             positions of a subset of heads; each all-to-all sends (P-1)/P of the local tensor.
    ring:    pass the local K and V chunk around the ring P-1 times (ring attention).
    """
    P = degree
    local = seq // P * batch
    if method == "ulysses":
        return (P - 1) / P * local * (2 * hidden + 2 * kv_hidden) * 2
    if method == "ring":
        return (P - 1) * local * 2 * kv_hidden * 2
    raise ValueError(f"unknown method {method!r}")


# ---------------------------------------------------------------- failures and checkpoints
def cluster_mtbf_hours(gpu_mtbf_hours: float, gpus: int) -> float:
    """Mean time between failures of the whole job if any one GPU (or its host) failing stops it."""
    return gpu_mtbf_hours / gpus


def optimal_checkpoint_interval(ckpt_s: float, mtbf_s: float) -> float:
    """Young's first-order optimum: checkpoint every sqrt(2 * C * M) seconds."""
    return math.sqrt(2 * ckpt_s * mtbf_s)


def useful_fraction(interval_s: float, ckpt_s: float, mtbf_s: float, restart_s: float) -> float:
    """Expected share of wall-clock time spent on progress that is kept.

    Lost per checkpoint period: the blocking checkpoint itself; per failure: on average half a
    period of recomputation plus the restart time.
    """
    lost = ckpt_s / (interval_s + ckpt_s) + (interval_s / 2 + restart_s) / mtbf_s
    return max(0.0, 1.0 - lost)


# ---------------------------------------------------------------- scaling
def scaling_efficiency(throughput: dict[int, float], mode: str = "strong") -> dict[int, float]:
    """Efficiency relative to the smallest run.

    strong: fixed total problem; ideal throughput grows linearly with GPUs.
    weak:   fixed problem per GPU; ideal per-GPU throughput stays constant.
    Both reduce to throughput(n) / (n / n0 * throughput(n0)) when throughput is total tokens/s.
    """
    n0 = min(throughput)
    base = throughput[n0] / n0
    return {n: throughput[n] / (n * base) for n in sorted(throughput)}


def amdahl_serial_fraction(n: int, speedup: float) -> float:
    """Serial fraction s implied by a measured speed-up on n workers: speedup = 1 / (s + (1-s)/n)."""
    return (n / speedup - 1) / (n - 1)
