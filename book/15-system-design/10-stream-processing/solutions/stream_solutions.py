"""Reference solutions for the chapter 15.10 exercises.

Exercise 1 (written part). With hop dividing size, an event belongs to size/hop
hopping windows, so the counts summed over all windows equal n * size / hop.
Tumbling windows are the special case hop == size.

Exercise 2 (written part). While the consumer is off, lag grows at the produce
rate. Afterwards it shrinks at (consume rate - produce rate), so catching up
takes outage * produce / (consume - produce). If the consumer is not faster than
the producer, lag never closes.

Exercise 3 (written part). A late event can fall in the gap between two sessions
and bridge them; any streaming session operator must be able to merge windows.

Exercise 4 (written part). A bounded id window dedupes only duplicates that
arrive within `capacity` distinct events of the original. Duplicates further
apart slip through, which is why idempotent writes at the sink are still needed.

Exercise 5 (written part). A larger bound lowers the watermark, so fewer events
are late: the error is non-increasing in the bound and a binary search over a
sorted list of candidate bounds finds the smallest acceptable one. The cost is
latency: results are delayed by about the bound.
"""
from __future__ import annotations

from collections import Counter, OrderedDict

from event_log import Broker
from stream_windows import Event, WatermarkWindower, count_error, exact_counts, hopping, tumbling


def hopping_counts(events: list[Event], size: float, hop: float) -> Counter:
    """Event-time counts per (key, hopping window)."""
    return exact_counts(events, lambda t: hopping(t, size, hop))


def catch_up_time(produce_rate: float, consume_rate: float, outage: float) -> float:
    """Seconds after the consumer restarts until its lag reaches zero (inf if it never does)."""
    if consume_rate <= produce_rate:
        return float("inf")
    return outage * produce_rate / (consume_rate - produce_rate)


def simulate_catch_up(produce_per_s: int, consume_per_s: int, outage: int) -> int:
    """Discrete simulation with a Broker: returns the seconds after restart until lag is zero."""
    b = Broker(1)
    n = 0
    for _ in range(outage):                       # consumer is down
        for _ in range(produce_per_s):
            b.produce("k", n)
            n += 1
    seconds = 0
    while b.lag("g") > 0:
        for _ in range(produce_per_s):
            b.produce("k", n)
            n += 1
        recs = b.poll("g", 0, consume_per_s)
        if recs:
            b.commit("g", 0, recs[-1].offset + 1)
        seconds += 1
    return seconds


def add_event_to_sessions(sessions: list[tuple[float, float, int]], t: float, gap: float) -> list[tuple[float, float, int]]:
    """Insert one event (possibly late) into sorted sessions (first, last, count), merging neighbours when it bridges them."""
    merged: list[list] = []
    new = [t, t, 1]
    for s in sorted(sessions):
        s = list(s)
        if s[1] + gap >= new[0] and new[1] + gap >= s[0]:        # overlaps or touches the new (growing) session
            new = [min(new[0], s[0]), max(new[1], s[1]), new[2] + s[2]]
        else:
            merged.append(s)
    merged.append(new)
    return [tuple(s) for s in sorted(merged)]          # type: ignore[misc]


def dedupe_by_id(ids: list[int], capacity: int) -> list[int]:
    """Drop ids already seen among the last `capacity` distinct ids; return the surviving stream."""
    seen: OrderedDict[int, None] = OrderedDict()
    out = []
    for i in ids:
        if i in seen:
            seen.move_to_end(i)
            continue
        out.append(i)
        seen[i] = None
        if len(seen) > capacity:
            seen.popitem(last=False)
    return out


def smallest_bound(events: list[Event], size: float, target_error: float, candidates: list[float]) -> float | None:
    """Smallest watermark bound (from sorted candidates) whose window-count error is at most target_error."""
    truth = exact_counts(events, lambda t: tumbling(t, size))

    def error(bound: float) -> float:
        w = WatermarkWindower(lambda t: tumbling(t, size), bound)
        for e in events:
            w.process(e)
        w.flush()
        return count_error(truth, w.final_counts())

    lo, hi = 0, len(candidates)
    while lo < hi:
        mid = (lo + hi) // 2
        if error(candidates[mid]) <= target_error:
            hi = mid
        else:
            lo = mid + 1
    return candidates[lo] if lo < len(candidates) else None


# Exercise 6 (written part). The error of HyperLogLog falls as 1.04 / sqrt(m): quadrupling the registers
# halves it. The memory cost grows linearly in m, so each halving of the error costs four times the memory.
def hll_error_by_registers(bits: tuple[int, ...], n_items: int = 20_000, seeds: int = 6) -> dict[int, float]:
    """Root-mean-square relative error of HyperLogLog for each b (m = 2**b registers)."""
    from stream_extras import HyperLogLog
    out = {}
    for b in bits:
        errs = []
        for seed in range(seeds):
            h = HyperLogLog(b)
            for i in range(n_items):
                h.add((seed, i))
            errs.append(h.estimate() / n_items - 1)
        out[b] = (sum(e * e for e in errs) / len(errs)) ** 0.5
    return out


# Exercise 7 (written part). A rule is a small state machine per key. Here: a user who makes five requests to
# distinct endpoints, each within 10 seconds of the previous one, is scanning; any gap resets the run.
def detect_scanner(requests: list[tuple[float, str, str]], n: int = 5, gap: float = 10.0) -> list[str]:
    """Users with n consecutive requests to n distinct paths, each at most `gap` after the previous one.
    requests are (time, user, path) in time order."""
    state: dict[str, list[tuple[float, str]]] = {}
    flagged: list[str] = []
    for t, user, path in requests:
        run = state.get(user, [])
        if run and (t - run[-1][0] > gap or path in {p for _, p in run}):
            run = []
        run = run + [(t, path)]
        state[user] = run
        if len(run) >= n and user not in flagged:
            flagged.append(user)
    return flagged
