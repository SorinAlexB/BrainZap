"""Solutions to the exercises of chapter 13.18."""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from app_stack import FakeClock, Tracer, ks_pvalue, ks_statistic, simulate_retries  # noqa: E402


def expected_sequential_calls(p: float, k: int) -> float:
    """The number of calls is min(G, k) where G is geometric with success probability p. E[min(G, k)] =
    sum_{j=0}^{k-1} P(G > j) = sum_{j<k} (1 - p)^j = (1 - (1 - p)^k) / p."""
    return (1.0 - (1.0 - p) ** k) / p


def exercise1() -> dict[str, float]:
    """(1 - 0.027) / 0.7 = 1.39 calls; the probability that all three are invalid is 0.3^3 = 0.027."""
    sim = simulate_retries(n=20000, p_valid=0.7, max_tries=3, seed=1)["sequential"]
    return {"formula": expected_sequential_calls(0.7, 3), "simulated": sim["mean_calls"], "no_valid": 0.3 ** 3, "simulated_no_valid": sim["failed"]}


def exercise2_self_times() -> dict[str, float]:
    """request: 3.0 - (0.4 + 2.0 + 0.2) = 0.4; retrieve 0.4; generate: 2.0 - 0.7 = 1.3; tool 0.7; check 0.2.
    The slowest by self time is generate (1.3 s). The root is longest by duration but most of it is spent in its children."""
    clock = FakeClock()
    tr = Tracer(clock)
    with tr.span("request"):
        with tr.span("retrieve"):
            clock.advance(0.4)
        with tr.span("generate"):
            clock.advance(1.3)
            with tr.span("tool"):
                clock.advance(0.7)
        with tr.span("check"):
            clock.advance(0.2)
        clock.advance(0.4)
    out: dict[str, float] = {}

    def walk(s):
        out[s.name] = round(s.self_time, 6)
        for c in s.children:
            walk(c)
    walk(tr.root)
    return out


def cost_report(log: list[dict]) -> dict[str, dict[str, float]]:
    """Per key: served calls, total cost, fallbacks (a call served after an earlier failed attempt for the same request) and
    blocked calls. In the log a request is a run of failed attempts ending in an 'ok' (served) or the end of the log."""
    rep: dict[str, dict[str, float]] = defaultdict(lambda: {"served": 0, "cost": 0.0, "fallbacks": 0, "blocked": 0})
    failed_before = defaultdict(int)
    for e in log:
        k = e["key"]
        if e["status"] == "quota":
            rep[k]["blocked"] += 1
        elif e["status"] == "ok":
            rep[k]["served"] += 1
            rep[k]["cost"] += e["cost"]
            if failed_before[k]:
                rep[k]["fallbacks"] += 1
            failed_before[k] = 0
        else:
            failed_before[k] += 1
    return dict(rep)


def first_drift_window(reference: np.ndarray, stream: np.ndarray, window: int, alpha: float = 0.01,
                       min_median_shift: float = 0.05) -> int | None:
    """Index of the first window that is both statistically significant and practically large. The second condition
    exists because with large windows a KS test flags differences far too small to matter."""
    ref_med = float(np.median(reference))
    for i in range(len(stream) // window):
        w = stream[i * window:(i + 1) * window]
        p = ks_pvalue(ks_statistic(reference, w), len(reference), len(w))
        if p < alpha and abs(float(np.median(w)) - ref_med) / ref_med >= min_median_shift:
            return i
    return None


def break_even_seconds_value(d_latency: float, d_calls: float, cost_per_call: float) -> float:
    """Parallel costs d_calls * cost_per_call more per request and saves d_latency seconds. They cost the same when one
    second is worth d_calls * cost_per_call / d_latency dollars; if your seconds are worth more, use parallel."""
    return d_calls * cost_per_call / d_latency


def exercise5() -> float:
    """From step 2: parallel makes 3.0 - 1.39 = 1.61 more calls and saves 3.14 - 1.74 = 1.40 s. At $0.004 per call the
    break-even is 1.61 * 0.004 / 1.40 = $0.0046 per second: choose parallel retries when a second of waiting costs the
    business more than about half a cent, for example in a live chat; use sequential retries for a batch job."""
    r = simulate_retries(n=4000, p_valid=0.7, max_tries=3)
    return break_even_seconds_value(r["sequential"]["mean_latency"] - r["parallel"]["mean_latency"],
                                    r["parallel"]["mean_calls"] - r["sequential"]["mean_calls"], 0.004)
