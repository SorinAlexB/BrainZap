"""Reference solutions for the chapter 15.1 exercises.

Exercise 1 (written part). Classify each fault:
(a) A leap-second bug makes every server's clock code spin at 100% CPU at the
    same instant: software fault, correlated across all nodes, so replicas do
    not help.
(b) One disk in a 3-way replicated storage cluster dies: hardware fault,
    independent; replication turns it into no failure at all.
(c) An engineer deploys a feature-store config pointing at last month's table:
    human fault; defences are validation in CI, gradual rollout and fast rollback.
(d) The model server's GPU driver leaks memory and the process dies every few
    days on every machine: software fault; crash-and-restart plus monitoring
    contain it while the bug is fixed.
"""
from __future__ import annotations

import numpy as np

from ddia_reliability import timeline_costs


def per_call_slow_budget(target: float, fanout: int) -> float:
    """Largest per-call slow probability p with 1 - (1 - p)**fanout <= target.

    Solve (1 - p)**n >= 1 - target for p: p = 1 - (1 - target)**(1/n).
    For small target this is about target / n."""
    if not 0 <= target < 1 or fanout < 1:
        raise ValueError("need 0 <= target < 1 and fanout >= 1")
    return 1.0 - (1.0 - target) ** (1.0 / fanout)


def error_budget_minutes(slo: float, days: float = 30.0) -> float:
    """Minutes of allowed unavailability in a window of `days` days at availability `slo`."""
    return (1.0 - slo) * days * 24 * 60


def hedged_latencies(primary: np.ndarray, backup: np.ndarray, hedge_after_ms: float) -> tuple[np.ndarray, float]:
    """Hedged requests (Dean and Barroso 2013): if the primary has not answered
    after `hedge_after_ms`, send the same request to a second replica and take
    whichever answers first.

    Returns (response times, fraction of requests that sent a hedge)."""
    response = np.minimum(primary, hedge_after_ms + backup)
    return response, float(np.mean(primary > hedge_after_ms))


def work_identity(followees: list[set[int]], threshold: float) -> tuple[float, float]:
    """Return (writes_per_post + lookups_per_read - 1, mean followees per user).

    The two are always equal. Proof: count follow edges (u follows v). An edge
    whose target v is not a celebrity costs one cache write when v posts; an
    edge whose target is a celebrity costs one lookup when u reads. Every edge
    is one or the other, so (with everyone posting and reading at the same
    rate) mean writes per post + mean celebrity lookups per read = edges / users
    = mean followees. The threshold only moves work between the write and the
    read side. Total work is linear in that split, so its minimum is always at
    an extreme (all-write if reads outnumber posts); what the hybrid buys is a
    cap on the worst single post (max_writes_per_post <= threshold), which
    bounds how long delivering one post takes."""
    c = timeline_costs(followees, threshold)
    mean_followees = sum(len(fs) for fs in followees) / len(followees)
    return c["writes_per_post"] + c["lookups_per_read"] - 1, mean_followees


def fifo_response_times(arrivals: np.ndarray, service: np.ndarray) -> np.ndarray:
    """Response times of a single-server first-in-first-out queue.

    Request i starts when it has arrived and the previous request has finished:
    start_i = max(arrival_i, finish_{i-1}); finish_i = start_i + service_i."""
    finish = 0.0
    out = np.empty(len(arrivals))
    for i, (a, s) in enumerate(zip(arrivals, service)):
        finish = max(a, finish) + s
        out[i] = finish - a
    return out


def open_vs_closed_loop(n: int, rate_per_ms: float, rng: np.random.Generator) -> dict[str, float]:
    """p95 of response time measured by an open-loop and a closed-loop load test
    against the same server (service 1 ms, or 100 ms with probability 1%).

    Open loop: requests arrive as a Poisson process at `rate_per_ms`, whatever
    the server is doing, as real users do. Closed loop: one client sends the
    next request only when the previous one returns, so it never builds a
    queue and measures only service times."""
    service = np.where(rng.random(n) < 0.01, 100.0, 1.0)
    arrivals = np.cumsum(rng.exponential(1.0 / rate_per_ms, size=n))
    open_rt = fifo_response_times(arrivals, service)
    closed_arrivals = np.concatenate([[0.0], np.cumsum(service)[:-1]])
    closed_rt = fifo_response_times(closed_arrivals, service)
    return {"open_p95": float(np.percentile(open_rt, 95)),
            "closed_p95": float(np.percentile(closed_rt, 95)),
            "utilisation": float(rate_per_ms * service.mean())}

