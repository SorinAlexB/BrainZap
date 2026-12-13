"""Operational metrics and alert rules, built from scratch for chapter 14.8.

Counter    a number that only goes up (rows processed, nulls seen); report the change per window
Gauge      a value that goes up and down (queue length, output table size)
Histogram  durations counted into buckets; percentiles are estimated from the buckets
MetricsRegistry  names the metrics, closes a window, and keeps the history
ThresholdRule / ChangeRule / evaluate_rules  alerts over that history
"""
from __future__ import annotations

import bisect
from collections.abc import Callable, Sequence
from dataclasses import dataclass


class Counter:
    """A monotone counter: it can be incremented, never decremented or reset."""

    def __init__(self) -> None:
        self.value = 0.0

    def inc(self, n: float = 1.0) -> None:
        if n < 0:
            raise ValueError("a counter cannot decrease")
        self.value += n


class Gauge:
    """The current level of something."""

    def __init__(self) -> None:
        self.value = 0.0

    def set(self, value: float) -> None:
        self.value = float(value)


class Histogram:
    """Counts of observations in buckets with upper edges `edges` plus one overflow bucket.

    Bucket i holds values in (edges[i-1], edges[i]] (the first from 0). `percentile`
    finds the bucket that contains the requested rank and interpolates linearly inside
    it, so its error is at most one bucket width. Values beyond the last edge can only
    be reported as that edge.
    """

    def __init__(self, edges: Sequence[float]) -> None:
        if list(edges) != sorted(set(edges)) or not edges or edges[0] <= 0:
            raise ValueError("edges must be positive, increasing and distinct")
        self.edges = list(edges)
        self.counts = [0] * (len(self.edges) + 1)
        self.n = 0
        self.total = 0.0

    def observe(self, x: float) -> None:
        self.counts[bisect.bisect_left(self.edges, x)] += 1
        self.n += 1
        self.total += x

    def percentile(self, q: float) -> float:
        if self.n == 0:
            raise ValueError("no observations")
        rank = q / 100 * self.n
        seen = 0
        for i, c in enumerate(self.counts):
            if c and seen + c >= rank:
                if i == len(self.edges):
                    return self.edges[-1]
                lo = self.edges[i - 1] if i else 0.0
                return lo + (self.edges[i] - lo) * (rank - seen) / c
            seen += c
        return self.edges[-1]


class MetricsRegistry:
    """Named metrics and a history of closed windows."""

    def __init__(self) -> None:
        self.counters: dict[str, Counter] = {}
        self.gauges: dict[str, Gauge] = {}
        self.histograms: dict[str, Histogram] = {}
        self.derived: dict[str, Callable[[dict[str, float]], float]] = {}
        self.history: list[dict[str, float]] = []
        self._last_total: dict[str, float] = {}

    def counter(self, name: str) -> Counter:
        return self.counters.setdefault(name, Counter())

    def gauge(self, name: str) -> Gauge:
        return self.gauges.setdefault(name, Gauge())

    def histogram(self, name: str, edges: Sequence[float] = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5)) -> Histogram:
        return self.histograms.setdefault(name, Histogram(edges))

    def derive(self, name: str, fn: Callable[[dict[str, float]], float]) -> None:
        """Register a metric computed from the other values of a closed window."""
        self.derived[name] = fn

    def close_window(self) -> dict[str, float]:
        """Snapshot every metric: counters as the increase since the last window, gauges as their level,
        histograms as count and p50/p95/p99. Histograms are reset for the next window."""
        row: dict[str, float] = {}
        for name, c in self.counters.items():
            row[name] = c.value - self._last_total.get(name, 0.0)
            self._last_total[name] = c.value
        for name, g in self.gauges.items():
            row[name] = g.value
        for name, h in self.histograms.items():
            row[f"{name}.count"] = h.n
            if h.n:
                for q in (50, 95, 99):
                    row[f"{name}.p{q}"] = h.percentile(q)
            self.histograms[name] = Histogram(h.edges)
        for name, fn in self.derived.items():
            row[name] = fn(row)
        self.history.append(row)
        return row


@dataclass
class ThresholdRule:
    """Fire when `metric` is above (or below) a limit for `for_windows` consecutive windows."""
    name: str
    metric: str
    limit: float
    direction: str = "above"          # "above" or "below"
    for_windows: int = 1

    def holds(self, row: dict[str, float]) -> bool:
        v = row.get(self.metric)
        if v is None:
            return False
        return v > self.limit if self.direction == "above" else v < self.limit


@dataclass
class ChangeRule:
    """Fire in a window when `metric` fell (or rose) by more than `fraction` of the previous window's value."""
    name: str
    metric: str
    fraction: float
    direction: str = "drop"           # "drop" or "rise"

    def holds_between(self, prev: dict[str, float], row: dict[str, float]) -> bool:
        a, b = prev.get(self.metric), row.get(self.metric)
        if a is None or b is None or a == 0:
            return False
        change = (b - a) / abs(a)
        return change < -self.fraction if self.direction == "drop" else change > self.fraction


def evaluate_rules(history: list[dict[str, float]], rules: list) -> list[tuple[int, str, str]]:
    """Replay `history` and return (window, rule name, "firing" | "resolved") events in order.

    A threshold rule fires in the window where its condition has held for `for_windows`
    windows in a row, and resolves in the first window where it stops holding. A change
    rule fires in the window of the change and resolves in the next window.
    """
    events: list[tuple[int, str, str]] = []
    active: set[str] = set()
    streak = {r.name: 0 for r in rules}
    for i, row in enumerate(history):
        for r in rules:
            if isinstance(r, ThresholdRule):
                streak[r.name] = streak[r.name] + 1 if r.holds(row) else 0
                now = streak[r.name] >= r.for_windows
            else:
                now = i > 0 and r.holds_between(history[i - 1], row)
            if now and r.name not in active:
                active.add(r.name)
                events.append((i, r.name, "firing"))
            elif not now and r.name in active:
                active.discard(r.name)
                events.append((i, r.name, "resolved"))
    return events
