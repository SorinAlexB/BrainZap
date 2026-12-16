"""Simulations for serving LLMs at scale: KV-cache memory, static versus continuous
batching, and autoscaling a GPU fleet on queue depth with cold starts.

All times are in decode steps or seconds of a toy clock; the point is the shape of the
trade-offs, not the absolute numbers of any one GPU.
"""
from __future__ import annotations

from collections.abc import Callable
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


# ---------------------------------------------------------------- roofline
GB = 1e9


def step_time_ms(params_b: float, tokens: int, kv_tokens: int, kv_per_token: int, mem_bw_gbs: float,
                 peak_tflops: float, bytes_per_param: int = 2) -> tuple[float, str]:
    """Time of one forward pass that processes `tokens` new tokens while reading `kv_tokens`
    cached tokens, on a roofline: the pass takes as long as the slower of moving the bytes
    (weights once, plus the KV cache) and doing the arithmetic (about 2 FLOPs per parameter
    per token). Returns (milliseconds, "memory" or "compute")."""
    bytes_moved = params_b * 1e9 * bytes_per_param + kv_tokens * kv_per_token
    flops = 2 * params_b * 1e9 * tokens
    t_mem = bytes_moved / (mem_bw_gbs * GB)
    t_cmp = flops / (peak_tflops * 1e12)
    return 1000 * max(t_mem, t_cmp), ("memory" if t_mem >= t_cmp else "compute")


def arithmetic_intensity(params_b: float, tokens: int, bytes_per_param: int = 2) -> float:
    """FLOPs per byte of weights read for a pass over `tokens` tokens (ignoring the KV cache)."""
    return 2 * params_b * 1e9 * tokens / (params_b * 1e9 * bytes_per_param)


# ---------------------------------------------------------------- a timed server
@dataclass
class TimedRequest:
    arrival_ms: float
    prompt: int          # prompt tokens
    output: int          # tokens to generate


@dataclass
class ServerStats:
    ttft: np.ndarray     # time to first token per request, ms
    tpot: np.ndarray     # mean time per output token after the first, ms
    finish: np.ndarray   # completion time per request, ms
    tokens: int          # output tokens produced

    def throughput(self) -> float:
        """Output tokens per second over the whole run."""
        return self.tokens / (self.finish.max() / 1000)

    def goodput(self, slo_ttft: float, slo_tpot: float) -> float:
        """Fraction of requests that met both latency targets."""
        return float(np.mean((self.ttft <= slo_ttft) & (self.tpot <= slo_tpot)))


def make_timed_requests(n: int, rate_per_s: float, seed: int = 0, mean_prompt: int = 600,
                        mean_output: int = 150) -> list[TimedRequest]:
    """Poisson arrivals; prompt and output lengths geometric around their means."""
    rng = np.random.default_rng(seed)
    gaps = rng.exponential(1000 / rate_per_s, size=n)
    prompts = rng.geometric(1 / mean_prompt, size=n)
    outputs = rng.geometric(1 / mean_output, size=n)
    return [TimedRequest(float(a), int(p), int(o)) for a, p, o in zip(np.cumsum(gaps), prompts, outputs)]


def simulate_server(requests: list[TimedRequest], max_batch: int, step: Callable[[int, int], float], mode: str = "stall",
                    chunk: int = 512, transfer_ms: float = 0.0) -> ServerStats:
    """Continuous batching on a clock. `step(new_tokens, kv_tokens)` returns the duration
    of one forward pass in ms. Prefill policies:

    - "stall": a newly admitted request's whole prompt runs inside the next pass, so every
      running sequence waits for it (one long pass, then decoding resumes);
    - "chunked": at most `chunk` prompt tokens per pass, mixed with the decodes;
    - "disagg": prompts run on a separate prefill worker (one at a time, first come first
      served); the KV cache then takes `transfer_ms` to reach the decode worker, whose
      passes contain only decodes.
    """
    n = len(requests)
    first, done = np.zeros(n), np.zeros(n)
    left_prompt = [r.prompt for r in requests]
    left_out = [r.output for r in requests]
    ctx = [0] * n
    ready_at = [r.arrival_ms for r in requests]          # when a request may join the decode batch
    if mode == "disagg":
        free = 0.0
        for i, r in enumerate(requests):
            start = max(free, r.arrival_ms)
            free = start + step(r.prompt, 0)
            first[i] = free                               # prefill emits the first token
            ready_at[i] = free + transfer_ms
            left_prompt[i], ctx[i], left_out[i] = 0, r.prompt + 1, r.output - 1
    t, nxt, active = 0.0, 0, []
    order = sorted(range(n), key=lambda i: ready_at[i])
    while nxt < n or active:
        while nxt < n and ready_at[order[nxt]] <= t and len(active) < max_batch:
            i = order[nxt]
            nxt += 1
            if left_out[i] == 0:
                done[i] = max(first[i], t)
            else:
                active.append(i)
        if not active:
            t = ready_at[order[nxt]]
            continue
        budget = chunk if mode == "chunked" else 10 ** 9
        new_tokens, emitting = 0, []
        for i in active:
            if left_prompt[i] > 0:
                take = min(left_prompt[i], budget)
                budget -= take
                new_tokens += take
                left_prompt[i] -= take
                ctx[i] += take
                if left_prompt[i] == 0:
                    emitting.append(i)                    # the pass that finishes a prompt yields its first token
            else:
                new_tokens += 1
                emitting.append(i)
        t += step(new_tokens, sum(ctx[i] for i in active))
        for i in emitting:
            if first[i] == 0:
                first[i] = t
            ctx[i] += 1
            left_out[i] -= 1
            if left_out[i] == 0:
                done[i] = t
        active = [i for i in active if left_out[i] > 0]
    arrival = np.array([r.arrival_ms for r in requests])
    outs = np.array([r.output for r in requests])
    tpot = np.where(outs > 1, (done - first) / np.maximum(outs - 1, 1), 0.0)
    return ServerStats(first - arrival, tpot, done, int(outs.sum()))


# ---------------------------------------------------------------- prefix caching and routing
def make_prefix_requests(n: int, n_prefixes: int, seed: int = 0, zipf_a: float = 1.2) -> list[int]:
    """Which shared prefix (system prompt, document, conversation history) each request
    starts with. Popularity follows a Zipf law: a few prefixes are very common."""
    rng = np.random.default_rng(seed)
    ranks = np.arange(1, n_prefixes + 1)
    p = ranks ** -zipf_a
    return [int(x) for x in rng.choice(n_prefixes, size=n, p=p / p.sum())]


class LRUPrefixCache:
    """A replica's KV cache for prefixes, holding at most `capacity` of them."""

    def __init__(self, capacity: int):
        self.capacity, self.keys = capacity, []

    def lookup(self, key: int) -> bool:
        hit = key in self.keys
        if hit:
            self.keys.remove(key)
        elif len(self.keys) >= self.capacity:
            self.keys.pop(0)
        self.keys.append(key)
        return hit


def route(prefixes: list[int], replicas: int, capacity: int, policy: str, slack: float = 0.25) -> dict:
    """Send each request to a replica and report the prefix-cache hit rate and the load
    imbalance (busiest replica's requests / mean). Policies:

    - "round_robin": replicas in turn, blind to content;
    - "affinity": always the replica hash(prefix) picks, so a prefix's cache stays in one place;
    - "bounded": affinity, unless that replica already has more than (1 + slack) times the
      mean load so far; then the least-loaded replica.
    """
    caches = [LRUPrefixCache(capacity) for _ in range(replicas)]
    load = [0] * replicas
    hits = 0
    for k, key in enumerate(prefixes):
        if policy == "round_robin":
            r = k % replicas
        else:
            r = key % replicas
            if policy == "bounded" and load[r] + 1 > (1 + slack) * (k + 1) / replicas:
                r = min(range(replicas), key=lambda j: load[j])
        load[r] += 1
        hits += caches[r].lookup(key)
    return {"hit_rate": hits / len(prefixes), "imbalance": max(load) / (len(prefixes) / replicas)}


# ---------------------------------------------------------------- parallelism and cost
def tensor_parallel_plan(params_b: float, tp: int, gpu_gb: float, layers: int, hidden: int, batch: int,
                         link_gbs: float, bytes_per_param: int = 2, reserve_frac: float = 0.1) -> dict:
    """Split every layer's weights over `tp` GPUs. Each GPU keeps 1/tp of the weights; each
    layer then needs two all-reduces of the activations (batch × hidden values), and a ring
    all-reduce moves 2 (tp − 1) / tp of that data per GPU. Returns GB of KV room per GPU and the
    communication time per decode step in ms."""
    weights_per_gpu = params_b * bytes_per_param / tp
    kv_room = gpu_gb * (1 - reserve_frac) - weights_per_gpu
    if tp == 1:
        comm_ms = 0.0
    else:
        per_allreduce = 2 * (tp - 1) / tp * batch * hidden * bytes_per_param
        comm_ms = 1000 * layers * 2 * per_allreduce / (link_gbs * GB)
    return {"weights_gb": round(weights_per_gpu, 1), "kv_room_gb": round(kv_room, 1), "fits": kv_room > 0,
            "comm_ms": round(comm_ms, 3)}


def cost_per_million_tokens(gpu_hour_usd: float, gpus: int, tokens_per_s: float) -> float:
    """Dollars per million output tokens for a replica of `gpus` GPUs at a sustained rate."""
    return gpu_hour_usd * gpus / (tokens_per_s * 3600) * 1e6


def load_sweep(rates: list[float], n: int, max_batch: int, step: Callable[[int, int], float],
               slo_ttft: float, slo_tpot: float, mode: str = "chunked", warmup: float = 0.1,
               seed: int = 0, **request_kw) -> list[dict]:
    """Open-loop benchmark: for each arrival rate, replay Poisson traffic and report the steady state.

    The first `warmup` share of requests (by arrival) is excluded from the latency statistics,
    because they meet an empty server.
    """
    rows = []
    for rate in rates:
        reqs = make_timed_requests(n, rate, seed=seed, **request_kw)
        s = simulate_server(reqs, max_batch, step, mode=mode)
        keep = slice(int(warmup * n), n)
        ttft, tpot = s.ttft[keep], s.tpot[keep]
        rows.append({"rate": rate, "tokens_per_s": s.throughput(),
                     "ttft_p50": float(np.percentile(ttft, 50)), "ttft_p99": float(np.percentile(ttft, 99)),
                     "tpot_p99": float(np.percentile(tpot, 99)),
                     "goodput": float(np.mean((ttft <= slo_ttft) & (tpot <= slo_tpot)))})
    return rows


def capacity_under_slo(rows: list[dict], target: float = 0.99) -> float | None:
    """Highest tested rate whose goodput meets the target, scanning up from the lowest rate."""
    best = None
    for r in sorted(rows, key=lambda r: r["rate"]):
        if r["goodput"] < target:
            break
        best = r["rate"]
    return best


def stall_latencies(rate_per_s: float, duration_s: float, service_ms: float, stall_at_s: float,
                    stall_s: float, closed_loop: bool) -> np.ndarray:
    """Latencies a load generator records when the server freezes once for `stall_s` seconds.

    Open loop: requests are scheduled every 1/rate seconds whatever happens, and latency is
    measured from the scheduled time. Closed loop: one client waits for each answer before it
    sends the next, so during the freeze it sends nothing and records a single slow request
    (coordinated omission).
    """
    gap = 1000 / rate_per_s
    stall_start, stall_end = stall_at_s * 1000, (stall_at_s + stall_s) * 1000
    free, t, out = 0.0, 0.0, []
    while t < duration_s * 1000:
        start = max(t, free)
        if stall_start <= start < stall_end:
            start = stall_end
        free = start + service_ms
        out.append(free - t)
        t = max(t + gap, free) if closed_loop else t + gap
    return np.array(out)
