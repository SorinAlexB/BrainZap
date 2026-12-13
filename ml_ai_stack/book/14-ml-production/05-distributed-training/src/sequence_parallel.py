"""Serving and sequence parallelism for chapter 14.5: (1) replicas for serving, which scale throughput but not latency; (2)
context (sequence) parallelism, where the sequence is split across 'devices' and attention is computed blockwise with the
online-softmax merge of chapter 12.10, checked against full attention."""
from __future__ import annotations

import math

import numpy as np
import torch


# ---------------------------------------------------------------- replicas for serving

def simulate_replicas(replicas: int, rate_per_s: float, service_s: float, n_requests: int = 20_000, seed: int = 0) -> dict[str, float]:
    """`replicas` identical servers behind one queue; Poisson arrivals, exponential service times with mean `service_s`.
    Returns the capacity (replicas / service_s), the achieved throughput, and the median and 95th percentile of the time in
    the system (waiting plus service)."""
    rng = np.random.default_rng(seed)
    arrivals = np.cumsum(rng.exponential(1 / rate_per_s, n_requests))
    service = rng.exponential(service_s, n_requests)
    free = np.zeros(replicas)
    lat = np.empty(n_requests)
    for i in range(n_requests):
        j = int(free.argmin())
        start = max(arrivals[i], free[j])
        free[j] = start + service[i]
        lat[i] = free[j] - arrivals[i]
    return {"capacity": replicas / service_s, "throughput": n_requests / free.max(), "p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95))}


def tensor_parallel_latency(service_s: float, degree: int, comm_s_per_extra_rank: float = 0.02, parallel_fraction: float = 0.95) -> float:
    """Latency of one request when its work is split over `degree` devices: the parallel part shrinks by `degree`, the serial
    part does not, and every extra rank adds communication (Amdahl's law with a communication term)."""
    return service_s * (1 - parallel_fraction) + service_s * parallel_fraction / degree + comm_s_per_extra_rank * (degree - 1)


# ---------------------------------------------------------------- context parallelism

def attention_reference(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool) -> torch.Tensor:
    s = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
    if causal:
        n = q.shape[-2]
        s = s.masked_fill(torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1), float("-inf"))
    return torch.softmax(s, dim=-1) @ v


def partial_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, q_start: int, k_start: int, causal: bool):
    """Attention of the queries of one chunk against the keys of ONE chunk, without normalising: returns the row maximum m,
    the sum l of exp(s - m) and the unnormalised output o = exp(s - m) V. These three numbers are all that has to be kept."""
    s = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
    if causal:
        qi = torch.arange(q_start, q_start + q.shape[-2])[:, None]
        ki = torch.arange(k_start, k_start + k.shape[-2])[None, :]
        s = s.masked_fill(ki > qi, float("-inf"))
    m = s.max(dim=-1, keepdim=True).values
    p = torch.exp(s - m)
    return m, p.sum(dim=-1, keepdim=True), p @ v


def merge(a, b):
    """Combine two partial results over disjoint sets of keys (the online-softmax rule): rescale each to the larger maximum."""
    (ma, la, oa), (mb, lb, ob) = a, b
    m = torch.maximum(ma, mb)
    ea, eb = torch.exp(ma - m), torch.exp(mb - m)
    return m, la * ea + lb * eb, oa * ea + ob * eb


def ring_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, devices: int, causal: bool = False) -> tuple[torch.Tensor, dict]:
    """Split the sequence into `devices` chunks. Device d keeps the queries of chunk d and starts with the keys and values of
    chunk d; in each of the `devices` rounds it computes a partial attention against the chunk it currently holds, merges it
    into its running result, and passes the chunk to its neighbour. With a causal mask a chunk from the future is skipped.
    A skipped chunk saves computation, not communication: the chunk still has to travel on for the devices after it. Returns the full output and statistics."""
    n = q.shape[-2]
    assert n % devices == 0
    c = n // devices
    outs, skipped = [], 0
    for d in range(devices):
        qd = q[..., d * c:(d + 1) * c, :]
        state = None
        for step in range(devices):
            src = (d - step) % devices                               # the chunk that has travelled round the ring to d
            if causal and src > d:
                skipped += 1
                continue
            part = partial_attention(qd, k[..., src * c:(src + 1) * c, :], v[..., src * c:(src + 1) * c, :], d * c, src * c, causal)
            state = part if state is None else merge(state, part)
        m, l, o = state
        outs.append(o / l)
    stats = {"chunk": c, "largest_score_piece": c * c, "full_scores": n * n, "kv_chunks_sent_per_device": devices - 1,
             "chunk_pairs_computed": devices * devices - skipped, "chunk_pairs_total": devices * devices}
    return torch.cat(outs, dim=-2), stats
