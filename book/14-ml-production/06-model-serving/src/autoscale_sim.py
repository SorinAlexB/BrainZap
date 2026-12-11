"""Autoscaling a model service: the Kubernetes HPA rule and a minute-by-minute simulation. Chapter 14.6."""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np


def hpa_desired(current: int, observed: float, target: float, tolerance: float = 0.10,
                min_replicas: int = 1, max_replicas: int = 100) -> int:
    """The Horizontal Pod Autoscaler rule: ceil(current * observed / target), with a dead band.

    If observed / target is within `tolerance` of 1, keep `current`. The result is
    clipped to [min_replicas, max_replicas]. A tiny epsilon keeps a product such as
    4 * 0.9 / 0.6 = 6.000000000000001 from being rounded up to 7.
    """
    if current < 1 or observed < 0 or target <= 0:
        raise ValueError("need current >= 1, observed >= 0, target > 0")
    ratio = observed / target
    if abs(ratio - 1.0) <= tolerance:
        desired = current
    else:
        desired = math.ceil(current * ratio - 1e-9)
    return max(min_replicas, min(max_replicas, desired))


def day_of_traffic(seed: int = 0) -> np.ndarray:
    """Requests per second observed in each of 1440 minutes: a daytime ramp, a spike, a bursty hour.

    The smooth rate is 150/s at night, rising to 600/s between 06:00 and 12:00 and falling back
    between 18:00 and 22:00. A +900/s spike runs 14:00-14:20, and from 16:00 to 18:00 a +500/s burst
    is on for 4 minutes of every 10. Each minute's arrivals are Poisson, so the observed rate is
    count / 60.
    """
    m = np.arange(1440)
    up = np.clip((m - 360) / 360, 0, 1)
    down = np.clip((1320 - m) / 240, 0, 1)
    base = 150 + 450 * np.minimum(up, down)
    rate = base.copy()
    rate[840:860] += 900
    for start in range(960, 1080, 10):
        rate[start:start + 4] += 500
    rng = np.random.default_rng(seed)
    return rng.poisson(rate * 60) / 60.0


@dataclass
class DayResult:
    name: str
    replica_hours: float
    bad_share: float          # share of minutes whose mean latency exceeds the target
    actions: int              # minutes in which the requested replica count changed
    peak_replicas: int
    trace: list[int]          # requested replicas at the end of each minute


def simulate(rates: np.ndarray, *, name: str, policy: str, fixed: int = 8, capacity: float = 200.0,
             target_util: float = 0.6, latency_target: float = 0.025, startup: int = 2,
             stabilization: int = 0, min_replicas: int = 2, max_replicas: int = 30) -> DayResult:
    """Simulate one day, a minute at a time.

    Each replica serves `capacity` requests/s (service time 1/capacity) and the load is split evenly
    over the replicas that are ready, so each is an M/M/1 queue with mean time 1/(capacity - load).
    A minute is bad when that mean exceeds `latency_target`, or no replica is ready. New replicas take
    `startup` minutes to become ready but are paid for from the minute they are requested.

    policy "fixed": always `fixed` replicas. Policy "hpa": every minute compute the HPA rule on the
    utilisation of the ready replicas; scale up at once, and scale down only to the highest
    recommendation of the last `stabilization` minutes (0 means no stabilisation).
    """
    ready_at: list[int] = [-1] * (fixed if policy == "fixed" else min_replicas)
    recs: deque[int] = deque(maxlen=max(1, stabilization + 1))
    paid, bad, actions, peak = 0, 0, 0, len(ready_at)
    trace: list[int] = []
    for minute, lam in enumerate(rates):
        ready = sum(t <= minute for t in ready_at)
        if ready == 0 or lam / ready >= capacity:
            bad += 1
        elif 1.0 / (capacity - lam / ready) > latency_target:
            bad += 1
        paid += len(ready_at)
        peak = max(peak, len(ready_at))
        if policy == "hpa" and ready > 0:
            util = lam / (ready * capacity)
            rec = hpa_desired(ready, util, target_util, 0.10, min_replicas, max_replicas)
            recs.append(rec)
            want = rec if rec >= len(ready_at) else min(max(recs), len(ready_at))
            if want > len(ready_at):
                ready_at += [minute + 1 + startup] * (want - len(ready_at))
                actions += 1
            elif want < len(ready_at):
                ready_at.sort()
                del ready_at[want:]                      # remove the newest (not yet ready first)
                actions += 1
        trace.append(len(ready_at))
    n = len(rates)
    return DayResult(name, paid / 60.0, bad / n, actions, peak, trace)
