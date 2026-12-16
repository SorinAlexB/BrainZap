"""Simulations for serving LLMs at scale: KV-cache memory, static versus continuous
batching, and autoscaling a GPU fleet on queue depth with cold starts.

All times are in decode steps or seconds of a toy clock; the point is the shape of the
trade-offs, not the absolute numbers of any one GPU.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil, floor

import numpy as np


# ---------------------------------------------------------------- memory
def kv_bytes_per_token(layers: int, kv_heads: int, head_dim: int, bytes_per_value: int = 2) -> int:
    """Keys and values for one token across all layers: 2 × layers × kv_heads × head_dim × bytes."""
    return 2 * layers * kv_heads * head_dim * bytes_per_value


def max_concurrent_sequences(gpu_gb: float, weights_gb: float, kv_per_token: int, tokens_per_seq: int,
                             reserve_frac: float = 0.1) -> int:
    """How many sequences of `tokens_per_seq` fit in the KV cache once the weights and a
    reserve for activations are subtracted from GPU memory."""
    free = gpu_gb * (1 - reserve_frac) - weights_gb
    if free <= 0:
        return 0
    return floor(free * 1024 ** 3 / (kv_per_token * tokens_per_seq))


# ---------------------------------------------------------------- batching
def make_requests(n: int, seed: int = 0, mean_out: int = 120, mean_gap: float = 6) -> list[tuple[int, int]]:
    """(arrival step, output length) pairs: arrivals about every `mean_gap` steps, output
    lengths geometric with the given mean (a few long answers, many short ones)."""
    rng = np.random.default_rng(seed)
    arrivals = np.cumsum(rng.poisson(mean_gap, size=n))
    lengths = rng.geometric(1 / mean_out, size=n)
    return [(int(a), int(l)) for a, l in zip(arrivals, lengths)]


@dataclass
class BatchResult:
    finish: list[int]          # step at which each request finished
    steps: int                 # total decode steps the GPU ran
    busy_slots: int            # sum over steps of slots doing useful work

    def latencies(self, requests: list[tuple[int, int]]) -> np.ndarray:
        return np.array([f - a for f, (a, _) in zip(self.finish, requests)])

    def utilisation(self, slots: int) -> float:
        return self.busy_slots / (self.steps * slots) if self.steps else 0.0


def static_batching(requests: list[tuple[int, int]], slots: int) -> BatchResult:
    """Request-level batching: wait for up to `slots` queued requests, run the batch until
    its *longest* member finishes, then start the next batch."""
    finish = [0] * len(requests)
    t, i, busy, steps = 0, 0, 0, 0
    while i < len(requests):
        t = max(t, requests[i][0])
        batch = [j for j in range(i, len(requests)) if requests[j][0] <= t][:slots]
        longest = max(requests[j][1] for j in batch)
        for j in batch:
            finish[j] = t + longest
            busy += requests[j][1]
        t += longest
        steps += longest
        i = batch[-1] + 1
    return BatchResult(finish, steps, busy)


def continuous_batching(requests: list[tuple[int, int]], slots: int) -> BatchResult:
    """Iteration-level scheduling: after every decode step, finished sequences leave and
    waiting requests take their slots at once."""
    finish = [0] * len(requests)
    remaining: dict[int, int] = {}
    nxt, t, busy, steps = 0, 0, 0, 0
    while nxt < len(requests) or remaining:
        while nxt < len(requests) and requests[nxt][0] <= t and len(remaining) < slots:
            remaining[nxt] = requests[nxt][1]
            nxt += 1
        if not remaining:
            t = requests[nxt][0]
            continue
        t += 1
        steps += 1
        busy += len(remaining)
        for j in list(remaining):
            remaining[j] -= 1
            if remaining[j] == 0:
                finish[j] = t
                del remaining[j]
    return BatchResult(finish, steps, busy)


# ---------------------------------------------------------------- autoscaling
def queue_autoscale(arrivals_per_min: list[float], per_replica: float, start: int, cold_start_min: int,
                    target_queue_min: float = 1.0, min_replicas: int = 1, max_replicas: int = 50) -> dict:
    """Scale on queue depth: each minute, desired replicas = ceil((arrivals + queue / target) / per_replica).
    New replicas serve only after `cold_start_min` minutes (pulling and loading weights)."""
    ready, pending = start, []          # pending: minutes at which new replicas become ready
    queue, out = 0.0, {"ready": [], "queue": [], "replica_minutes": 0}
    for m, lam in enumerate(arrivals_per_min):
        ready += sum(1 for p in pending if p == m)
        pending = [p for p in pending if p > m]
        queue = max(0.0, queue + lam - ready * per_replica)
        desired = min(max_replicas, max(min_replicas, ceil((lam + queue / target_queue_min) / per_replica)))
        total = ready + len(pending)
        if desired > total:
            pending += [m + cold_start_min] * (desired - total)
        elif desired < ready and not pending:
            ready = desired
        out["ready"].append(ready)
        out["queue"].append(round(queue, 1))
        out["replica_minutes"] += ready + len(pending)
    return out
