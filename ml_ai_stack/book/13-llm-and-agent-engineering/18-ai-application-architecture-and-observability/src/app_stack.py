"""A small AI application stack: gateway, output guardrail with retries, tracing, a metrics catalogue and drift
detection (chapter 13.18). Everything is deterministic and uses fake providers, so nothing calls a network."""
from __future__ import annotations

import hashlib
import math
import random
import sys
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_BOOK = Path(__file__).resolve().parents[2]
for _p in (_BOOK / "14-cost-and-latency" / "src", _BOOK.parent / "14-ml-production" / "08-monitoring-and-drift" / "src"):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))
from drift_monitor import ks_pvalue, ks_statistic  # noqa: E402
from llm_cost import LARGE, SMALL, Price, Usage, cost, estimate_tokens, percentile  # noqa: E402


# ================================================================== 1. gateway

class RateLimited(Exception):
    """A provider answered with HTTP 429."""


class ProviderError(Exception):
    """A provider failed for another reason (timeout, 5xx)."""


class QuotaExceeded(Exception):
    """The caller's key has used up its allowance."""


class FakeProvider:
    """A model API stand-in. `fail_on` maps a call number (1-based) to the exception class it raises on that call."""

    def __init__(self, name: str, price: Price, fail_on: dict[int, type[Exception]] | None = None) -> None:
        self.name, self.price = name, price
        self.fail_on = fail_on or {}
        self.calls = 0

    def complete(self, prompt: str) -> dict:
        self.calls += 1
        if self.calls in self.fail_on:
            raise self.fail_on[self.calls](f"{self.name} call {self.calls}")
        return {"text": f"[{self.name}] answer to: {prompt[:30]}", "usage": Usage(estimate_tokens(prompt), 40)}


class Gateway:
    """One `complete` interface over several providers, tried in order. It enforces a per-key budget, falls back to the
    next provider on errors and rate limits, accounts the cost per key, and logs every call."""

    def __init__(self, providers: list[FakeProvider], quota_usd: dict[str, float]) -> None:
        self.providers, self.quota = providers, dict(quota_usd)
        self.spent: dict[str, float] = defaultdict(float)
        self.log: list[dict] = []

    def complete(self, key: str, prompt: str) -> dict:
        if self.spent[key] >= self.quota.get(key, 0.0):
            self.log.append({"key": key, "provider": None, "status": "quota"})
            raise QuotaExceeded(key)
        last: Exception | None = None
        for p in self.providers:
            try:
                out = p.complete(prompt)
            except (RateLimited, ProviderError) as e:
                self.log.append({"key": key, "provider": p.name, "status": type(e).__name__})
                last = e
                continue
            c = cost(out["usage"], p.price)
            self.spent[key] += c
            self.log.append({"key": key, "provider": p.name, "status": "ok", "cost": c})
            return {**out, "provider": p.name, "cost": c}
        raise ProviderError(f"all providers failed: {last}")


# ================================================================== 2. output guardrail with retries

def valid_output(text: str) -> bool:
    """The format check of the chapter: non-empty and a line of the form 'ANSWER: <text>'."""
    t = text.strip()
    return t.startswith("ANSWER:") and len(t) > len("ANSWER:") + 1


COMPLAINT_WORDS = ("this is wrong", "that's wrong", "not what i asked", "useless", "speak to a human", "talk to a person")


def detect_complaint(user_message: str) -> bool:
    low = user_message.lower()
    return any(w in low for w in COMPLAINT_WORDS)


def simulate_retries(n: int = 4000, p_valid: float = 0.7, max_tries: int = 3, median_s: float = 2.0, sigma: float = 0.5,
                     seed: int = 0) -> dict[str, dict[str, float]]:
    """Latency and cost of two retry policies for an output that fails validation with probability 1 - p_valid.
    Sequential: try, validate, try again (up to max_tries); latency adds up. Parallel: send max_tries requests at once
    and take the first valid one; latency is the fastest valid attempt, cost is always max_tries calls.
    Reports mean and p95 latency, mean number of calls, and the share of requests with no valid output."""
    rng = np.random.default_rng(seed)
    seq_lat, par_lat, seq_calls = [], [], []
    seq_fail = par_fail = 0
    for _ in range(n):
        lat = rng.lognormal(math.log(median_s), sigma, max_tries)
        ok = rng.random(max_tries) < p_valid
        total, calls, done = 0.0, 0, False
        for i in range(max_tries):
            total += lat[i]
            calls += 1
            if ok[i]:
                done = True
                break
        seq_lat.append(total); seq_calls.append(calls); seq_fail += not done
        if ok.any():
            par_lat.append(float(lat[ok].min()))
        else:
            par_lat.append(float(lat.max())); par_fail += 1
    f = lambda xs: {"mean_latency": float(np.mean(xs)), "p95_latency": percentile(list(xs), 95)}     # noqa: E731
    return {"sequential": {**f(seq_lat), "mean_calls": float(np.mean(seq_calls)), "failed": seq_fail / n},
            "parallel": {**f(par_lat), "mean_calls": float(max_tries), "failed": par_fail / n}}


def route_to_human(failures: int, last_user_message: str, max_failures: int = 2) -> bool:
    """Hand off when the output has failed validation `max_failures` times or the user is complaining."""
    return failures >= max_failures or detect_complaint(last_user_message)


# ================================================================== 3. tracing

class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def advance(self, seconds: float) -> None:
        self.t += seconds


@dataclass
class Span:
    name: str
    start: float
    end: float = 0.0
    tokens: int = 0
    cost: float = 0.0
    children: list["Span"] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def self_time(self) -> float:
        """Time spent in this span excluding its children."""
        return self.duration - sum(c.duration for c in self.children)

    def total(self, attr: str) -> float:
        return getattr(self, attr) + sum(c.total(attr) for c in self.children)


class Tracer:
    """Records nested spans. Use `with tracer.span('name') as s:`; set s.tokens and s.cost inside."""

    def __init__(self, clock: FakeClock) -> None:
        self.clock = clock
        self.root: Span | None = None
        self._stack: list[Span] = []

    @contextmanager
    def span(self, name: str):
        s = Span(name, self.clock.t)
        (self._stack[-1].children.append(s) if self._stack else None)
        if not self._stack:
            self.root = s
        self._stack.append(s)
        try:
            yield s
        finally:
            s.end = self.clock.t
            self._stack.pop()


def render_tree(span: Span, indent: int = 0) -> list[str]:
    line = f"{'  ' * indent}{span.name:<{24 - 2 * indent}} {span.duration * 1000:7.0f} ms  tokens {span.tokens:5d}  cost ${span.cost:.5f}"
    return [line] + [l for c in span.children for l in render_tree(c, indent + 1)]


def slowest_span(span: Span) -> Span:
    """The span with the largest time of its own (excluding children)."""
    best = span
    for c in span.children:
        cand = slowest_span(c)
        if cand.self_time > best.self_time:
            best = cand
    return best


# ================================================================== 4. metrics catalogue

def make_request_log(n: int = 5000, seed: int = 0) -> list[dict]:
    """A synthetic log. Half of the requests use prompt v1 and half v2; v2 breaks the output format more often. A hidden
    satisfaction level drives the session length (the north-star metric) so that the metrics relate to it differently."""
    rng = random.Random(seed)
    log = []
    for i in range(n):
        v = "v1" if i % 2 == 0 else "v2"
        fmt_fail = rng.random() < (0.04 if v == "v1" else 0.12)
        refused = rng.random() < 0.03
        guard = fmt_fail and rng.random() < 0.8 or rng.random() < 0.01
        stopped = rng.random() < 0.02                                      # generation hit the length limit
        turns = 1 + int(rng.expovariate(1 / 3.0))
        in_tok = int(rng.lognormvariate(math.log(600), 0.5))
        out_tok = int(rng.lognormvariate(math.log(180), 0.6))
        happy = 1.0 - 0.7 * fmt_fail - 0.5 * refused - 0.2 * stopped
        session = max(1.0, rng.gauss(10 * happy + 0.4 * turns, 1.5))
        log.append({"prompt_version": v, "format_failure": fmt_fail, "refusal": refused, "guardrail": guard, "stopped": stopped,
                    "turns": turns, "input_tokens": in_tok, "output_tokens": out_tok, "session_minutes": session})
    return log


def metric_table(log: list[dict]) -> dict[str, dict[str, float]]:
    """The catalogue of rates and distributions, overall and by prompt version."""
    def summarise(rows):
        return {"format_failure_rate": float(np.mean([r["format_failure"] for r in rows])),
                "refusal_rate": float(np.mean([r["refusal"] for r in rows])),
                "guardrail_rate": float(np.mean([r["guardrail"] for r in rows])),
                "stopped_rate": float(np.mean([r["stopped"] for r in rows])),
                "turns_mean": float(np.mean([r["turns"] for r in rows])),
                "input_tokens_p50": percentile([r["input_tokens"] for r in rows], 50),
                "input_tokens_p95": percentile([r["input_tokens"] for r in rows], 95),
                "output_tokens_p50": percentile([r["output_tokens"] for r in rows], 50),
                "output_tokens_p95": percentile([r["output_tokens"] for r in rows], 95)}
    out = {"all": summarise(log)}
    for v in sorted({r["prompt_version"] for r in log}):
        out[v] = summarise([r for r in log if r["prompt_version"] == v])
    return out


def north_star_correlations(log: list[dict]) -> dict[str, float]:
    """Correlation of each per-request metric with the north-star metric (session length in minutes)."""
    y = np.array([r["session_minutes"] for r in log])
    keys = ["format_failure", "refusal", "guardrail", "stopped", "turns", "input_tokens", "output_tokens"]
    return {k: float(np.corrcoef(np.array([float(r[k]) for r in log]), y)[0, 1]) for k in keys}


# ================================================================== 5. drift

def prompt_hash(system_prompt: str) -> str:
    """A short, stable identifier of a prompt, logged with every request."""
    return hashlib.sha256(system_prompt.encode()).hexdigest()[:8]


def detect_prompt_change(logged_hashes: list[str]) -> list[int]:
    """Positions where the logged prompt hash differs from the previous request: the moments a prompt was edited."""
    return [i for i in range(1, len(logged_hashes)) if logged_hashes[i] != logged_hashes[i - 1]]


def simulate_output_lengths(n: int, shift: float = 0.0, seed: int = 0) -> np.ndarray:
    """Output lengths in tokens; `shift` raises the log-median, as when an upstream model update makes answers longer."""
    return np.random.default_rng(seed).lognormal(math.log(180) + shift, 0.6, n)


def length_drift_test(reference: np.ndarray, current: np.ndarray, alpha: float = 0.01) -> dict[str, float | bool]:
    """Two-sample KS test of the output-length distribution against a reference window."""
    d = ks_statistic(reference, current)
    p = ks_pvalue(d, len(reference), len(current))
    return {"ks": d, "p_value": p, "drift": p < alpha}
