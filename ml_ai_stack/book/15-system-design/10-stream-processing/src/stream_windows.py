"""Event time vs processing time, windows, watermarks and late events.

Every event has an `event_time` (when it happened) and an `arrival` (when the
stream processor saw it, i.e. its processing time). Network delay makes the two
differ and reorders events. Windows are intervals of event time. A watermark is
the processor's estimate "no event with event time below W will arrive any
more"; it fires windows that end before W. If the estimate is wrong, an event
arrives late.
"""
from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Event:
    id: int
    key: str
    event_time: float
    arrival: float


Window = tuple[float, float]       # [start, end)


def make_events(n: int, seed: int = 0, rate: float = 5.0, mean_delay: float = 3.0, straggler_share: float = 0.02,
                straggler_delay: float = 60.0, keys: tuple[str, ...] = ("a", "b", "c")) -> list[Event]:
    """n events with Poisson event times (about `rate` per second) and network delays.

    Most delays are exponential with mean `mean_delay`; a share `straggler_share`
    are delayed by `straggler_delay` seconds on top (a phone that was offline).
    The result is sorted by arrival, which is the order the processor sees.
    """
    rng = random.Random(seed)
    t = 0.0
    events = []
    for i in range(n):
        t += rng.expovariate(rate)
        delay = rng.expovariate(1 / mean_delay) + (straggler_delay if rng.random() < straggler_share else 0.0)
        events.append(Event(i, rng.choice(keys), t, t + delay))
    return sorted(events, key=lambda e: (e.arrival, e.id))


def tumbling(t: float, size: float) -> list[Window]:
    """The one fixed-size, non-overlapping window containing t."""
    start = math.floor(t / size) * size
    return [(start, start + size)]


def hopping(t: float, size: float, hop: float) -> list[Window]:
    """All windows of length `size` starting at multiples of `hop` that contain t (size/hop of them when hop divides size)."""
    k_max = math.floor(t / hop)
    k_min = math.floor((t - size) / hop) + 1
    return [(k * hop, k * hop + size) for k in range(k_min, k_max + 1) if k * hop <= t < k * hop + size]


def sessions(times: list[float], gap: float) -> list[tuple[float, float, int]]:
    """Session windows of one key: events closer than `gap` to the previous one share a session.

    Returns (first event time, last event time, number of events) per session.
    """
    out: list[list] = []
    for t in sorted(times):
        if out and t - out[-1][1] <= gap:
            out[-1][1], out[-1][2] = t, out[-1][2] + 1
        else:
            out.append([t, t, 1])
    return [tuple(s) for s in out]          # type: ignore[misc]


def exact_counts(events: list[Event], assign) -> Counter:
    """Ground truth by event time, as a batch job over the complete data would compute it."""
    c: Counter = Counter()
    for e in events:
        for w in assign(e.event_time):
            c[(e.key, w)] += 1
    return c


def processing_time_counts(events: list[Event], size: float) -> Counter:
    """What you get if you window by arrival time instead (the 'easy' implementation)."""
    c: Counter = Counter()
    for e in events:
        for w in tumbling(e.arrival, size):
            c[(e.key, w)] += 1
    return c


@dataclass
class WindowResult:
    key: str
    window: Window
    count: int
    kind: str            # "final" when the watermark closed it, "update" for a correction within allowed lateness


@dataclass
class WatermarkWindower:
    """Counts events per (key, window) and fires a window when the watermark passes its end.

    watermark = (largest event time seen so far) - `bound`: the processor assumes events are at most
    `bound` seconds out of order. An event whose window the watermark has already passed is late.
    Late events are dropped (and kept in `late`) unless the window is still within `allowed_lateness`,
    in which case it is counted and an updated result is emitted.
    """
    assign: object
    bound: float
    allowed_lateness: float = 0.0
    results: list[WindowResult] = field(default_factory=list)
    late: list[Event] = field(default_factory=list)
    max_event_time: float = -math.inf
    counts: dict = field(default_factory=dict)
    fired: set = field(default_factory=set)

    @property
    def watermark(self) -> float:
        return self.max_event_time - self.bound

    def process(self, e: Event) -> None:
        wm = self.watermark
        for w in self.assign(e.event_time):
            if w[1] + self.allowed_lateness <= wm:             # window already discarded
                self.late.append(e)
                continue
            self.counts[(e.key, w)] = self.counts.get((e.key, w), 0) + 1
            if (e.key, w) in self.fired:                       # window closed, but still within allowed lateness
                self.results.append(WindowResult(e.key, w, self.counts[(e.key, w)], "update"))
        self.max_event_time = max(self.max_event_time, e.event_time)
        self._fire()

    def _fire(self) -> None:
        wm = self.watermark
        for (k, w), c in sorted(self.counts.items(), key=lambda kv: (kv[0][1], kv[0][0])):
            if w[1] <= wm and (k, w) not in self.fired:
                self.fired.add((k, w))
                self.results.append(WindowResult(k, w, c, "final"))

    def flush(self) -> None:
        """End of input: the watermark jumps to infinity and everything fires."""
        self.max_event_time = math.inf
        self._fire()

    def final_counts(self) -> Counter:
        """Last emitted value per (key, window)."""
        c: Counter = Counter()
        for r in self.results:
            c[(r.key, r.window)] = r.count
        return c


def count_error(truth: Counter, got: Counter) -> float:
    """Total absolute difference between two window-count tables, as a fraction of the true total."""
    keys = set(truth) | set(got)
    return sum(abs(truth[k] - got[k]) for k in keys) / sum(truth.values())
