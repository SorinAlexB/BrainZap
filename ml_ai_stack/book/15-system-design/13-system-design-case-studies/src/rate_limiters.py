"""Four rate limiters. Each takes the request time `t` (seconds) explicitly,
so tests and simulations control the clock."""
from __future__ import annotations

import math
from collections import deque


class TokenBucket:
    """Holds up to `capacity` tokens, refilled at `rate` tokens per second.

    A request that costs `cost` tokens is allowed if that many are available.
    Allows bursts of up to `capacity`, and `rate` per second on average.
    """

    def __init__(self, capacity: float, rate: float):
        self.capacity = capacity
        self.rate = rate
        self.tokens = capacity
        self.last = None

    def allow(self, t: float, cost: float = 1.0) -> bool:
        if self.last is not None:
            self.tokens = min(self.capacity, self.tokens + (t - self.last) * self.rate)
        self.last = t
        if self.tokens >= cost:
            self.tokens -= cost
            return True
        return False


class FixedWindow:
    """At most `limit` requests in each window [k*window, (k+1)*window)."""

    def __init__(self, limit: int, window: float):
        self.limit = limit
        self.window = window
        self.current = None
        self.count = 0

    def allow(self, t: float) -> bool:
        k = math.floor(t / self.window)
        if k != self.current:
            self.current, self.count = k, 0
        if self.count < self.limit:
            self.count += 1
            return True
        return False


class SlidingWindowLog:
    """Exact: at most `limit` allowed requests in any window (t - window, t].

    Memory grows with `limit`: it keeps one timestamp per allowed request.
    """

    def __init__(self, limit: int, window: float):
        self.limit = limit
        self.window = window
        self.log: deque[float] = deque()

    def allow(self, t: float) -> bool:
        while self.log and self.log[0] <= t - self.window:
            self.log.popleft()
        if len(self.log) < self.limit:
            self.log.append(t)
            return True
        return False


class SlidingWindowCounter:
    """Approximate sliding window with two counters.

    Estimate = previous window's count * (fraction of it still inside the
    sliding window) + current window's count. Assumes the previous window's
    requests were spread evenly.
    """

    def __init__(self, limit: int, window: float):
        self.limit = limit
        self.window = window
        self.current = None
        self.cur_count = 0
        self.prev_count = 0

    def estimate(self, t: float) -> float:
        elapsed = t - self.current * self.window
        return self.prev_count * (1 - elapsed / self.window) + self.cur_count

    def allow(self, t: float) -> bool:
        k = math.floor(t / self.window)
        if self.current is None or k != self.current:
            self.prev_count = self.cur_count if self.current == k - 1 else 0
            self.current, self.cur_count = k, 0
        if self.estimate(t) + 1 <= self.limit:
            self.cur_count += 1
            return True
        return False


def max_in_any_window(times: list[float], window: float) -> int:
    """Largest number of events inside any half-open interval (s - window, s]."""
    ts = sorted(times)
    best, lo = 0, 0
    for hi, t in enumerate(ts):
        while ts[lo] <= t - window:
            lo += 1
        best = max(best, hi - lo + 1)
    return best
