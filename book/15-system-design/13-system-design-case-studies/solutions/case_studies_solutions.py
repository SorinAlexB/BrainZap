"""Reference solutions for the chapter 15.13 exercises.

Exercise 5 (written part). The sliding window counter allows a request when
prev * (1 - f) + cur + 1 <= L, where f in [0, 1) is the elapsed fraction of the
current window. The true number of allowed requests in the sliding window
(t - W, t] is at most (requests of the previous window that are still inside) +
cur <= prev + cur. Since cur <= L - prev * (1 - f), the true count is at most
L + prev * f < L + prev <= 2L. So the counter can overshoot, but never reaches 2L.
The worst case puts all of the previous window's requests at its very end.
"""
from __future__ import annotations

from collections import OrderedDict

from news_feed import simulate
from rate_limiters import SlidingWindowCounter, TokenBucket, max_in_any_window


# Exercise 1
def code_length(n_codes: float, alphabet: int = 62) -> int:
    """Smallest k with alphabet**k >= n_codes (integer arithmetic, no float log)."""
    k, capacity = 1, alphabet
    while capacity < n_codes:
        k += 1
        capacity *= alphabet
    return k


# Exercise 2
TIMESTAMP_BITS, MACHINE_BITS, SEQUENCE_BITS = 41, 10, 12


class SnowflakeIds:
    """64-bit ids: 41 bits of milliseconds since `epoch_ms`, 10 bits machine, 12 bits sequence.

    Ids from one machine increase strictly; ids from different machines never clash.
    The caller passes the clock reading so tests can control it.
    """

    def __init__(self, machine_id: int, epoch_ms: int = 0):
        if not 0 <= machine_id < 2**MACHINE_BITS:
            raise ValueError("machine_id needs 10 bits")
        self.machine_id = machine_id
        self.epoch_ms = epoch_ms
        self.last_ms = -1
        self.sequence = 0

    def next_id(self, now_ms: int) -> int:
        ms = now_ms - self.epoch_ms
        if ms < self.last_ms:
            raise RuntimeError("clock moved backwards")
        if ms == self.last_ms:
            self.sequence += 1
            if self.sequence >= 2**SEQUENCE_BITS:
                raise RuntimeError("4096 ids in one millisecond: wait for the next one")
        else:
            self.last_ms, self.sequence = ms, 0
        return (ms << (MACHINE_BITS + SEQUENCE_BITS)) | (self.machine_id << SEQUENCE_BITS) | self.sequence


def parse_snowflake(id_: int) -> tuple[int, int, int]:
    """(milliseconds since epoch, machine id, sequence)."""
    seq = id_ & (2**SEQUENCE_BITS - 1)
    machine = (id_ >> SEQUENCE_BITS) & (2**MACHINE_BITS - 1)
    return id_ >> (MACHINE_BITS + SEQUENCE_BITS), machine, seq


# Exercise 3
class KeyedTokenBuckets:
    """One token bucket per key, created on first use; idle buckets are evicted.

    A bucket idle for at least capacity / rate seconds is full again, so
    dropping it and recreating it later changes nothing. If more than `max_keys`
    keys are active, the least recently used one is dropped early, which can
    only make the limiter more lenient for that key.
    """

    def __init__(self, capacity: float, rate: float, max_keys: int = 100_000):
        self.capacity, self.rate, self.max_keys = capacity, rate, max_keys
        self.buckets: OrderedDict[str, TokenBucket] = OrderedDict()

    def allow(self, key: str, t: float, cost: float = 1.0) -> bool:
        refill_time = self.capacity / self.rate
        while self.buckets:
            oldest = next(iter(self.buckets.values()))
            if t - oldest.last < refill_time:
                break
            self.buckets.popitem(last=False)
        bucket = self.buckets.pop(key, None) or TokenBucket(self.capacity, self.rate)
        self.buckets[key] = bucket                   # most recently used goes last
        if len(self.buckets) > self.max_keys:
            self.buckets.popitem(last=False)
        return bucket.allow(t, cost)


# Exercise 4
def best_threshold(graph, thresholds, max_post_writes: int, n_posts: int = 2000,
                   n_reads: int = 20000) -> tuple[int, int]:
    """Among thresholds whose worst single post stays within max_post_writes,
    return (threshold, total operations) with the fewest total operations."""
    best = None
    for th in thresholds:
        svc, _ = simulate(graph, "hybrid", n_posts, n_reads, celebrity_threshold=th)
        if svc.max_post_writes > max_post_writes:
            continue
        total = svc.writes + svc.reads
        if best is None or total < best[1]:
            best = (th, total)
    if best is None:
        raise ValueError("no threshold meets the write cap")
    return best


# Exercise 5
def counter_overshoot_example(limit: int = 10, window: float = 60.0) -> list[float]:
    """Request times for which a SlidingWindowCounter lets through more than
    `limit` requests inside one sliding window."""
    late = [window - 0.001 * (limit - i) for i in range(limit)]       # end of window 0
    mid = [window * 1.5 + 0.001 * i for i in range(limit)]            # halfway into window 1
    return late + mid


def counter_overshoot(limit: int = 10, window: float = 60.0) -> int:
    lim = SlidingWindowCounter(limit, window)
    allowed = [t for t in counter_overshoot_example(limit, window) if lim.allow(t)]
    return max_in_any_window(allowed, window)


def counter_overshoot_bound(limit: int) -> int:
    """Strict upper bound from the docstring proof: fewer than 2 * limit."""
    return 2 * limit - 1

