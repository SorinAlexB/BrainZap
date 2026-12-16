"""Solutions to the exercises of chapter 14.14."""
from __future__ import annotations

from math import ceil

from llm_fleet import BatchResult


def gpus_for_concurrency(concurrent: int, avg_tokens: int, kv_per_token: int, gpu_gb: float,
                         weights_gb: float, reserve_frac: float = 0.1) -> int:
    """Replicas (one model copy per GPU) needed to hold `concurrent` sequences of
    `avg_tokens` tokens in their KV caches."""
    per_gpu = (gpu_gb * (1 - reserve_frac) - weights_gb) * 1024 ** 3 / (kv_per_token * avg_tokens)
    if per_gpu < 1:
        raise ValueError("not even one sequence fits on this GPU")
    return ceil(concurrent / int(per_gpu))


def autoscale_with_floor(arrivals_per_min: list[float], per_replica: float, start: int, cold_start_min: int,
                         floor: list[int], target_queue_min: float = 1.0) -> dict:
    """Queue-based autoscaling, plus a scheduled minimum per minute. The floor for
    minute m is requested cold_start_min minutes earlier, so warm capacity is ready on time."""
    ready, pending, queue = start, [], 0.0
    out = {"ready": [], "queue": [], "replica_minutes": 0}
    n = len(arrivals_per_min)
    for m, lam in enumerate(arrivals_per_min):
        ready += sum(1 for p in pending if p == m)
        pending = [p for p in pending if p > m]
        queue = max(0.0, queue + lam - ready * per_replica)
        ahead = floor[min(n - 1, m + cold_start_min)]
        desired = max(ceil((lam + queue / target_queue_min) / per_replica), ahead, floor[m], 1)
        total = ready + len(pending)
        if desired > total:
            pending += [m + cold_start_min] * (desired - total)
        elif desired < ready and not pending:
            ready = desired
        out["ready"].append(ready)
        out["queue"].append(round(queue, 1))
        out["replica_minutes"] += ready + len(pending)
    return out


def cap_lengths(requests: list[tuple[int, int]], cap: int) -> list[tuple[int, int]]:
    """Apply a max_tokens limit to every request."""
    return [(a, min(n, cap)) for a, n in requests]


def continuous_with_prefill(requests: list[tuple[int, int]], slots: int, prefill_steps: int) -> BatchResult:
    """Continuous batching where a newly admitted request first spends `prefill_steps`
    steps processing its prompt (occupying a slot) before it produces tokens. The
    finish time therefore includes the prefill."""
    finish = [0] * len(requests)
    remaining: dict[int, int] = {}
    nxt, t, busy, steps = 0, 0, 0, 0
    while nxt < len(requests) or remaining:
        while nxt < len(requests) and requests[nxt][0] <= t and len(remaining) < slots:
            remaining[nxt] = requests[nxt][1] + prefill_steps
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


def largest_batch_under_tpot(params_b: float, ctx_tokens: int, kv_per_token: int, mem_bw_gbs: float,
                             peak_tflops: float, target_ms: float, max_batch: int = 4096) -> int:
    """Largest decode batch whose step time stays within `target_ms`, when every sequence
    holds `ctx_tokens` of context. Step time grows with the batch, so search upward."""
    from llm_fleet import step_time_ms
    best = 0
    for b in range(1, max_batch + 1):
        ms, _ = step_time_ms(params_b, b, b * ctx_tokens, kv_per_token, mem_bw_gbs, peak_tflops)
        if ms > target_ms:
            break
        best = b
    return best
