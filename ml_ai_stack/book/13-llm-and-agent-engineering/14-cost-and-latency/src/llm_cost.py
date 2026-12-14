"""Cost and latency for LLM applications: token accounting, a cost calculator,
agent-loop cost with and without prompt caching, latency percentiles,
exact and semantic caches, batching, and model routing.

All prices in this module are ILLUSTRATIVE, made-up numbers in the range of
2025-2026 list prices. Plug in your provider's current price sheet before
making decisions.
"""
from __future__ import annotations

import math
import random
import re
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass
from typing import Callable

import numpy as np

# --------------------------------------------------------------- prices


@dataclass(frozen=True)
class Price:
    """Dollars per million tokens, plus multipliers relative to `input`."""
    name: str
    input: float
    output: float
    cache_write_mult: float = 1.25   # writing a prefix into the cache
    cache_read_mult: float = 0.10    # reading a cached prefix
    batch_discount: float = 0.50     # fraction off for asynchronous batch jobs


SMALL = Price("small-model (illustrative)", input=0.25, output=1.25)
LARGE = Price("large-model (illustrative)", input=4.00, output=20.00)


@dataclass
class Usage:
    input_tokens: int = 0            # uncached input
    output_tokens: int = 0
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(self.input_tokens + other.input_tokens, self.output_tokens + other.output_tokens,
                     self.cache_write_tokens + other.cache_write_tokens,
                     self.cache_read_tokens + other.cache_read_tokens)


def cost(usage: Usage, price: Price, batch: bool = False) -> float:
    """Dollar cost of a usage record."""
    m = 1e-6
    total = (usage.input_tokens * price.input
             + usage.cache_write_tokens * price.input * price.cache_write_mult
             + usage.cache_read_tokens * price.input * price.cache_read_mult
             + usage.output_tokens * price.output) * m
    return total * (1 - price.batch_discount) if batch else total


def estimate_tokens(text: str) -> int:
    """Rule of thumb for English: about 4 characters per token. Use the
    provider's tokenizer or token-counting endpoint for real numbers."""
    return math.ceil(len(text) / 4)


# ------------------------------------------------------- agent loop cost

def agent_loop_usage(system_tokens: int, step_tokens: int, output_tokens: int, steps: int,
                     cache: bool = False) -> Usage:
    """Token usage of an agent that resends its whole history every step.

    With S = system_tokens, s = step_tokens (new input per step: a tool
    result or user turn) and o = output_tokens, request i (1-based) sends
    S + i*s + (i-1)*o input tokens: the system prompt, all i inputs so far,
    and the i - 1 earlier outputs.

    With prompt caching, request i reads from the cache exactly what request
    i - 1 sent (the shared prefix) and writes the rest: the previous output
    plus the new input (request 1 writes everything).
    """
    total = Usage()
    previous_input = 0
    for i in range(1, steps + 1):
        sent = system_tokens + i * step_tokens + (i - 1) * output_tokens
        if cache:
            total += Usage(0, output_tokens, cache_write_tokens=sent - previous_input,
                           cache_read_tokens=previous_input)
        else:
            total += Usage(sent, output_tokens)
        previous_input = sent
    return total


def agent_loop_input_closed_form(system_tokens: int, step_tokens: int, output_tokens: int,
                                 steps: int) -> int:
    """Uncached input tokens summed over n steps:
    sum_{i=1..n} [S + i*s + (i-1)*o] = n*S + s*n(n+1)/2 + o*n(n-1)/2."""
    n, S, s, o = steps, system_tokens, step_tokens, output_tokens
    return n * S + s * n * (n + 1) // 2 + o * n * (n - 1) // 2


# --------------------------------------------------------------- latency

def request_latency(input_tokens: int, output_tokens: int, overhead_s: float = 0.2,
                    prefill_tok_per_s: float = 5000.0, decode_tok_per_s: float = 50.0) -> dict:
    """Simple latency model: TTFT = overhead + input/prefill_rate;
    TPOT = 1/decode_rate; total = TTFT + TPOT * (output_tokens - 1)."""
    ttft = overhead_s + input_tokens / prefill_tok_per_s
    tpot = 1.0 / decode_tok_per_s
    return {"ttft": ttft, "tpot": tpot, "total": ttft + tpot * max(0, output_tokens - 1)}


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolation percentile (the same rule as numpy's default)."""
    xs = sorted(values)
    if not xs:
        raise ValueError("empty")
    pos = (len(xs) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return float(xs[lo] + (xs[hi] - xs[lo]) * (pos - lo))


def required_concurrency(requests_per_s: float, latency_s: float) -> float:
    """Little's law: requests in flight L = arrival rate x time in system."""
    return requests_per_s * latency_s


# ----------------------------------------------------------------- caches

class ExactCache:
    """LRU cache with a time-to-live, keyed on the exact normalized prompt."""

    def __init__(self, capacity: int = 1000, ttl_s: float = 3600.0,
                 clock: Callable[[], float] = time.monotonic):
        self.capacity, self.ttl, self.clock = capacity, ttl_s, clock
        self.data: OrderedDict[str, tuple[float, str]] = OrderedDict()
        self.hits = self.misses = 0

    @staticmethod
    def key(prompt: str) -> str:
        return " ".join(prompt.lower().split())

    def get(self, prompt: str) -> str | None:
        k = self.key(prompt)
        item = self.data.get(k)
        if item is None or self.clock() - item[0] > self.ttl:
            if item is not None:
                del self.data[k]                      # expired
            self.misses += 1
            return None
        self.data.move_to_end(k)                      # mark as recently used
        self.hits += 1
        return item[1]

    def put(self, prompt: str, answer: str) -> None:
        k = self.key(prompt)
        self.data[k] = (self.clock(), answer)
        self.data.move_to_end(k)
        while len(self.data) > self.capacity:
            self.data.popitem(last=False)             # evict least recently used


def bow_vector(text: str) -> Counter:
    return Counter(re.findall(r"[a-z0-9]+", text.lower()))


def cosine(a: Counter, b: Counter) -> float:
    dot = sum(a[t] * b[t] for t in a)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


class SemanticCache:
    """Return a cached answer if a stored prompt is similar enough.

    Similarity here is cosine over bag-of-words counts, a stand-in for an
    embedding model. The threshold trades hit rate for wrong answers."""

    def __init__(self, threshold: float = 0.9,
                 embed: Callable[[str], Counter] = bow_vector):
        self.threshold, self.embed = threshold, embed
        self.items: list[tuple[Counter, str, str]] = []
        self.hits = self.misses = 0

    def get(self, prompt: str) -> tuple[str, str, float] | None:
        """Return (answer, matched prompt, similarity) or None."""
        v = self.embed(prompt)
        best = max(((cosine(v, e), p, a) for e, p, a in self.items), default=None)
        if best and best[0] >= self.threshold:
            self.hits += 1
            return best[2], best[1], best[0]
        self.misses += 1
        return None

    def put(self, prompt: str, answer: str) -> None:
        self.items.append((self.embed(prompt), prompt, answer))


# --------------------------------------------------------------- batching

def batch_throughput(batch_size: int, fixed_s: float = 0.5, per_item_s: float = 0.02) -> dict:
    """Server-side batching model: one batch takes fixed + per_item * B seconds.
    Throughput rises with B; every request waits for the whole batch."""
    t = fixed_s + per_item_s * batch_size
    return {"batch_time_s": t, "throughput_per_s": batch_size / t}


# ---------------------------------------------------------------- routing

@dataclass(frozen=True)
class Query:
    text: str
    hard: bool


def make_queries(n: int = 1000, frac_hard: float = 0.3, seed: int = 0) -> list[Query]:
    rng = random.Random(seed)
    return [Query(f"q{i}", rng.random() < frac_hard) for i in range(n)]


def fake_answer_correct(model: str, q: Query) -> bool:
    """Stand-in models (not real ones): the small one is good on easy queries
    and weak on hard ones; the large one is good on both."""
    p = {("small", False): 0.95, ("small", True): 0.55,
         ("large", False): 0.97, ("large", True): 0.90}[(model, q.hard)]
    return random.Random(f"{model}|{q.text}").random() < p


def fake_router_says_hard(q: Query, accuracy: float = 0.9) -> bool:
    """A stand-in difficulty classifier that is right `accuracy` of the time."""
    right = random.Random(f"router|{q.text}").random() < accuracy
    return q.hard if right else not q.hard


def evaluate_strategy(queries: list[Query], strategy: str, in_tok: int = 800, out_tok: int = 200,
                      router_accuracy: float = 0.9) -> dict:
    """Quality and cost per query for 'small', 'large', 'route' or 'cascade'.

    route:   a classifier sends predicted-hard queries to the large model.
    cascade: always try small; escalate to large when the small model's
             answer fails a check (modelled as: it is wrong and the check
             notices with probability 0.8, or it is right and the check
             falsely rejects with probability 0.05).
    """
    one = Usage(in_tok, out_tok)
    c_small, c_large = cost(one, SMALL), cost(one, LARGE)
    correct, dollars = 0, 0.0
    for q in queries:
        if strategy in ("small", "large"):
            ok, d = fake_answer_correct(strategy, q), (c_small if strategy == "small" else c_large)
        elif strategy == "route":
            model = "large" if fake_router_says_hard(q, router_accuracy) else "small"
            ok, d = fake_answer_correct(model, q), (c_large if model == "large" else c_small)
        elif strategy == "cascade":
            ok_small = fake_answer_correct("small", q)
            r = random.Random(f"check|{q.text}").random()
            escalate = (not ok_small and r < 0.8) or (ok_small and r < 0.05)
            ok = fake_answer_correct("large", q) if escalate else ok_small
            d = c_small + (c_large if escalate else 0.0)
        else:
            raise ValueError(strategy)
        correct += ok
        dollars += d
    return {"accuracy": correct / len(queries), "cost_per_1k": 1000 * dollars / len(queries)}


# ------------------------------------------------------------ calculator

def monthly_cost(requests_per_day: float, input_tokens: int, output_tokens: int, price: Price,
                 cached_prefix_tokens: int = 0, cache_hit_rate: float = 0.0,
                 response_cache_hit_rate: float = 0.0, batch_fraction: float = 0.0,
                 days: int = 30) -> dict:
    """Monthly spend for one workload.

    - response_cache_hit_rate: fraction of requests answered from an exact or
      semantic cache (no model call at all);
    - cached_prefix_tokens / cache_hit_rate: of each request's input, this
      many tokens are a shared prefix that hits the provider's prompt cache
      with this probability (a miss writes it to the cache);
    - batch_fraction: share of model calls sent through a batch API.
    """
    calls = requests_per_day * days * (1 - response_cache_hit_rate)
    prefix = min(cached_prefix_tokens, input_tokens)
    rest = input_tokens - prefix
    hit = Usage(rest, output_tokens, cache_read_tokens=prefix)
    miss = Usage(rest, output_tokens, cache_write_tokens=prefix) if prefix else Usage(input_tokens, output_tokens)
    per_call_online = cache_hit_rate * cost(hit, price) + (1 - cache_hit_rate) * cost(miss, price)
    per_call_batch = cache_hit_rate * cost(hit, price, batch=True) + (1 - cache_hit_rate) * cost(miss, price, batch=True)
    total = calls * ((1 - batch_fraction) * per_call_online + batch_fraction * per_call_batch)
    baseline = requests_per_day * days * cost(Usage(input_tokens, output_tokens), price)
    return {"model_calls": calls, "monthly_usd": total, "baseline_usd": baseline,
            "saving": 1 - total / baseline if baseline else 0.0}


def lognormal_latencies(n: int, median_s: float, sigma: float, seed: int = 0) -> list[float]:
    """Synthetic request latencies with a long right tail."""
    rng = np.random.default_rng(seed)
    return list(rng.lognormal(mean=math.log(median_s), sigma=sigma, size=n))
