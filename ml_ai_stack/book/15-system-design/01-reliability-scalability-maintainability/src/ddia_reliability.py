"""Percentiles, tail latency under fan-out, availability arithmetic and
timeline fan-out load, from chapter 15.1 (Reliable, scalable, maintainable systems)."""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


# ---------------------------------------------------------------- percentiles

def percentile(values: Sequence[float], p: float) -> float:
    """The p-th percentile (0 <= p <= 100), interpolating linearly between the
    two closest ranks. This is NumPy's default definition."""
    xs = sorted(values)
    if not xs:
        raise ValueError("percentile of an empty list")
    if not 0 <= p <= 100:
        raise ValueError("p must be in [0, 100]")
    pos = (len(xs) - 1) * p / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return float(xs[lo] + (xs[hi] - xs[lo]) * (pos - lo))


def sample_latencies(n: int, rng: np.random.Generator, median_ms: float = 10.0,
                     slow_prob: float = 0.01, pause_ms: tuple[float, float] = (100.0, 300.0)) -> np.ndarray:
    """n response times in ms: a log-normal body around `median_ms`, plus, with
    probability `slow_prob`, a pause (garbage collection, retransmit) drawn
    uniformly from `pause_ms`."""
    t = rng.lognormal(mean=math.log(median_ms), sigma=0.4, size=n)
    slow = rng.random(n) < slow_prob
    t[slow] += rng.uniform(*pause_ms, size=int(slow.sum()))
    return t


def fanout_latencies(n_requests: int, fanout: int, rng: np.random.Generator, **kwargs) -> np.ndarray:
    """End-user response times when each request calls `fanout` backends in
    parallel and must wait for the slowest one."""
    calls = sample_latencies(n_requests * fanout, rng, **kwargs).reshape(n_requests, fanout)
    return calls.max(axis=1)


def prob_any_slow(p: float, n: int) -> float:
    """P(at least one of n independent calls is slow) when each is slow with probability p."""
    return 1.0 - (1.0 - p) ** n


class LatencyHistogram:
    """Counts of response times in fixed-width buckets [k*w, (k+1)*w).

    Histograms from many servers can be merged by adding counts, and a
    percentile of the merged histogram is within one bucket width of the
    exact (nearest-rank) percentile of all the raw values."""

    def __init__(self, width_ms: float = 1.0, max_ms: float = 2000.0):
        self.width = width_ms
        self.counts = np.zeros(int(math.ceil(max_ms / width_ms)) + 1, dtype=np.int64)

    def record(self, values: Sequence[float]) -> None:
        idx = np.minimum((np.asarray(values) // self.width).astype(int), len(self.counts) - 1)
        np.add.at(self.counts, idx, 1)

    def merge(self, other: LatencyHistogram) -> LatencyHistogram:
        if other.width != self.width or len(other.counts) != len(self.counts):
            raise ValueError("can only merge histograms with the same buckets")
        out = LatencyHistogram(self.width, (len(self.counts) - 1) * self.width)
        out.counts = self.counts + other.counts
        return out

    def percentile(self, p: float) -> float:
        """Upper edge of the bucket holding the nearest-rank p-th percentile."""
        total = int(self.counts.sum())
        if total == 0:
            raise ValueError("empty histogram")
        rank = max(1, math.ceil(p / 100 * total))
        k = int(np.searchsorted(np.cumsum(self.counts), rank))
        return (k + 1) * self.width


# --------------------------------------------------------------- availability

def availability_series(*parts: float) -> float:
    """Availability of a chain that is up only when every part is up (independent failures)."""
    return math.prod(parts)


def availability_parallel(*parts: float) -> float:
    """Availability of redundant copies, up when at least one is up (independent failures)."""
    return 1.0 - math.prod(1.0 - a for a in parts)


def downtime_per_year_minutes(availability: float) -> float:
    """Expected minutes of downtime in a 365-day year."""
    return (1.0 - availability) * 365 * 24 * 60


def expected_failures_per_day(n_components: int, mttf_years: float) -> float:
    """Expected failures per day among n components with the given mean time to failure."""
    return n_components / (mttf_years * 365)


# ---------------------------------------------------------- timeline fan-out

def make_follow_graph(n_users: int, follows_per_user: int, rng: np.random.Generator,
                      zipf_s: float = 1.0) -> list[set[int]]:
    """followees[u] = set of users u follows. Each user picks `follows_per_user`
    accounts at random, weighting account j by 1 / (j + 1)**zipf_s, so a few
    accounts collect most followers (a heavy tail, like real social networks)."""
    w = 1.0 / np.arange(1, n_users + 1) ** zipf_s
    picks = rng.choice(n_users, size=(n_users, follows_per_user), p=w / w.sum())
    return [set(int(v) for v in row) - {u} for u, row in enumerate(picks)]


def follower_counts(followees: list[set[int]]) -> np.ndarray:
    """followers[v] = number of users following v."""
    counts = np.zeros(len(followees), dtype=np.int64)
    for fs in followees:
        for v in fs:
            counts[v] += 1
    return counts


def timeline_costs(followees: list[set[int]], threshold: float) -> dict[str, float]:
    """Work per post and per home-timeline read for the hybrid design.

    Accounts with more than `threshold` followers are "celebrities": their posts
    are stored once and merged in at read time (fan-out on read). Everyone
    else's posts are copied into each follower's cached timeline at write time
    (fan-out on write). Every user posts and reads at the same rate.

    threshold = inf  -> pure fan-out on write (everything precomputed).
    threshold < 0    -> pure fan-out on read (nothing precomputed).

    Returns mean and max cache writes per post, and mean store lookups per
    read (one for the cached timeline plus one per celebrity followed)."""
    followers = follower_counts(followees)
    celeb = followers > threshold
    writes = np.where(celeb, 0, followers)
    reads = np.array([1 + sum(1 for v in fs if celeb[v]) for fs in followees])
    return {"writes_per_post": float(writes.mean()), "max_writes_per_post": float(writes.max()),
            "lookups_per_read": float(reads.mean())}
