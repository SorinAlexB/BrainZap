"""Goodput and prefill/decode disaggregation for chapter 13.14: throughput versus goodput as the batch grows, and a small
discrete-event simulation of one shared server (prefills stall everyone's decoding) against separate prefill and decode pools.
All times are simulated seconds; the numbers describe the model, not any real server."""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np

STEP_BASE_S = 0.025          # one decode step with a single stream
STEP_PER_STREAM_S = 0.0004   # extra per additional stream in the batch
PREFILL_TOK_PER_S = 8000.0
KV_TRANSFER_S = 0.05


def decode_step_s(active: int) -> float:
    return STEP_BASE_S + STEP_PER_STREAM_S * max(active, 1)


@dataclass(frozen=True)
class Request:
    arrival: float
    prompt_tokens: int
    output_tokens: int


def make_workload(rate_per_s: float, duration_s: float, seed: int = 0, prompt_median: int = 1000, prompt_sigma: float = 0.8,
                  output_median: int = 150, output_sigma: float = 0.5) -> list[Request]:
    rng = np.random.default_rng(seed)
    t, out = 0.0, []
    while True:
        t += rng.exponential(1 / rate_per_s)
        if t > duration_s:
            return out
        out.append(Request(t, max(16, int(rng.lognormal(math.log(prompt_median), prompt_sigma))),
                           max(2, int(rng.lognormal(math.log(output_median), output_sigma)))))


def meets_slo(ttft: float, tpot: float, slo_ttft: float, slo_tpot: float) -> bool:
    return ttft <= slo_ttft and tpot <= slo_tpot


def goodput(results: list[tuple[float, float]], duration_s: float, slo_ttft: float, slo_tpot: float) -> float:
    """Requests per second that met BOTH the time-to-first-token and the time-per-output-token objectives."""
    return sum(meets_slo(a, b, slo_ttft, slo_tpot) for a, b in results) / duration_s


# ---------------------------------------------------------------- throughput versus goodput as the batch grows

def capacity_per_s(batch: int, mean_prompt: float = 1377.0, mean_output: float = 170.0) -> float:
    """Requests per second a server with `batch` slots can sustain: slots divided by the time one request occupies a slot."""
    service = mean_prompt / PREFILL_TOK_PER_S + mean_output * decode_step_s(batch)
    return batch / service


def batch_sweep(batch_sizes: list[int], utilisation: float = 0.8, duration_s: float = 120.0, slo_ttft: float = 1.0, slo_tpot: float = 0.045,
                seed: int = 0) -> list[dict]:
    """Operate a server with B slots at a fixed share of the load it can sustain, and measure what users get. Each request
    waits for a free slot, is prefilled, then decodes at the step time of the batch it joined. A larger B lets the server take
    more requests per second (throughput rises) and makes every step slower, so the time-per-token objective is eventually
    missed by everyone and goodput collapses."""
    rows = []
    for B in batch_sizes:
        rate = utilisation * capacity_per_s(B)
        reqs = make_workload(rate, duration_s, seed)
        free = [0.0] * B
        heapq.heapify(free)
        results = []
        for r in reqs:
            start = max(r.arrival, heapq.heappop(free))
            busy = min(B, 1 + sum(f > start for f in free))
            tpot = decode_step_s(busy)
            prefill = r.prompt_tokens / PREFILL_TOK_PER_S
            results.append((start - r.arrival + prefill + tpot, tpot))
            heapq.heappush(free, start + prefill + tpot * r.output_tokens)
        rows.append({"batch": B, "throughput": len(reqs) / duration_s, "goodput": goodput(results, duration_s, slo_ttft, slo_tpot),
                     "p95_ttft": float(np.percentile([a for a, _ in results], 95)), "tpot": float(np.mean([b for _, b in results]))})
    return rows


# ---------------------------------------------------------------- shared server versus separate pools

def simulate_shared(reqs: list[Request], max_active: int = 32) -> list[tuple[float, float]]:
    """One worker doing both jobs. Whenever a request is waiting and there is room, it prefills the oldest one first, and
    every active request waits for that prefill: its tokens stop for the prefill's duration. Returns (ttft, tpot) per request."""
    reqs = sorted(reqs, key=lambda r: r.arrival)
    t, i = 0.0, 0
    waiting: list[Request] = []
    active: list[dict] = []
    out = []
    while i < len(reqs) or waiting or active:
        while i < len(reqs) and reqs[i].arrival <= t:
            waiting.append(reqs[i]); i += 1
        if waiting and len(active) < max_active:
            r = waiting.pop(0)
            t += r.prompt_tokens / PREFILL_TOK_PER_S
            active.append({"r": r, "left": r.output_tokens - 1, "first": t + decode_step_s(len(active) + 1)})
            continue
        if active:
            t += decode_step_s(len(active))
            for a in active:
                a["left"] -= 1
            for a in [a for a in active if a["left"] <= 0]:
                active.remove(a)
                n = a["r"].output_tokens
                out.append((a["first"] - a["r"].arrival, (t - a["first"]) / max(n - 1, 1)))
            continue
        t = max(t, reqs[i].arrival) if i < len(reqs) else t
    return out


def simulate_pools(reqs: list[Request], n_prefill: int, n_decode: int, max_active: int = 32) -> list[tuple[float, float]]:
    """Prefill instances do only prefills, FCFS; the KV cache is then moved to a decode instance (a constant cost); decode
    instances do only decoding, so no prefill ever interrupts a stream."""
    reqs = sorted(reqs, key=lambda r: r.arrival)
    free = [0.0] * n_prefill
    heapq.heapify(free)
    ready = []                                             # (time the KV cache arrives at the decode pool, request)
    for r in reqs:
        start = max(r.arrival, heapq.heappop(free))
        end = start + r.prompt_tokens / PREFILL_TOK_PER_S
        heapq.heappush(free, end)
        ready.append((end + KV_TRANSFER_S, r))
    ready.sort(key=lambda x: x[0])
    # decode instances, each a continuous batch; assign each request to the instance with the fewest active streams at its arrival
    inst = [{"t": 0.0, "active": [], "queue": []} for _ in range(n_decode)]
    for k, (when, r) in enumerate(ready):
        inst[k % n_decode]["queue"].append((when, r))
    out = []
    for d in inst:
        t, q = 0.0, d["queue"]
        j = 0
        active: list[dict] = []
        while j < len(q) or active:
            while j < len(q) and q[j][0] <= t and len(active) < max_active:
                when, r = q[j]
                active.append({"r": r, "left": r.output_tokens - 1, "first": max(t, when) + decode_step_s(len(active) + 1)})
                j += 1
            if active:
                t += decode_step_s(len(active))
                for a in active:
                    a["left"] -= 1
                for a in [a for a in active if a["left"] <= 0]:
                    active.remove(a)
                    n = a["r"].output_tokens
                    out.append((a["first"] - a["r"].arrival, (t - a["first"]) / max(n - 1, 1)))
            elif j < len(q):
                t = q[j][0]
    return out


def best_pool_split(reqs: list[Request], total: int, duration_s: float, slo_ttft: float, slo_tpot: float) -> list[dict]:
    """Every split of `total` instances into prefill and decode pools, with its goodput. The best split depends on the mix of
    prompt and output lengths, so it has to be searched for the workload at hand."""
    rows = []
    for p in range(1, total):
        res = simulate_pools(reqs, p, total - p)
        rows.append({"prefill": p, "decode": total - p, "goodput": goodput(res, duration_s, slo_ttft, slo_tpot),
                     "p95_ttft": float(np.percentile([a for a, _ in res], 95)), "p95_tpot": float(np.percentile([b for _, b in res], 95))})
    return rows
