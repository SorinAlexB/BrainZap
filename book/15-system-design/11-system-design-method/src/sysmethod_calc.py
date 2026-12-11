"""An estimation calculator for system design (chapter 15.11).

`Q` is a small unit-checked quantity: multiplying and dividing combine units,
adding different units raises an error, and `.to("req/s")` converts or fails.
That turns the classic back-of-the-envelope slips (per day versus per second,
bits versus bytes) into exceptions. The helpers below build on it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# unit name -> (factor to base unit, base dimension). Time base is the second,
# size base is the byte. Any other word is its own dimension (req, user, event...).
_UNITS: dict[str, tuple[float, str]] = {
    "s": (1.0, "s"), "ms": (1e-3, "s"), "us": (1e-6, "s"), "ns": (1e-9, "s"),
    "min": (60.0, "s"), "h": (3600.0, "s"), "day": (86400.0, "s"),
    "week": (7 * 86400.0, "s"), "month": (30 * 86400.0, "s"), "year": (365 * 86400.0, "s"),
    "B": (1.0, "B"), "KB": (1e3, "B"), "MB": (1e6, "B"), "GB": (1e9, "B"),
    "TB": (1e12, "B"), "PB": (1e15, "B"),
    "KiB": (1024.0, "B"), "MiB": (1024.0**2, "B"), "GiB": (1024.0**3, "B"), "TiB": (1024.0**4, "B"),
    "bit": (0.125, "B"), "Kbit": (125.0, "B"), "Mbit": (125e3, "B"), "Gbit": (125e6, "B"),
}


def _parse_units(spec: str) -> tuple[float, dict[str, int]]:
    """'MB/s' -> (1e6, {'B': 1, 's': -1}). Products with '*', quotients with '/'."""
    factor, dims = 1.0, {}
    spec = spec.strip()
    if spec in ("", "1"):
        return 1.0, {}
    parts = spec.split("/")
    for i, part in enumerate(parts):
        sign = 1 if i == 0 else -1
        for token in part.split("*"):
            token = token.strip()
            if token in ("", "1"):
                continue
            f, dim = _UNITS.get(token, (1.0, token))
            factor *= f ** sign
            dims[dim] = dims.get(dim, 0) + sign
    return factor, {d: e for d, e in dims.items() if e != 0}


def _fmt_dims(dims: dict[str, int]) -> str:
    if not dims:
        return "(dimensionless)"
    num = "*".join(d if e == 1 else f"{d}^{e}" for d, e in sorted(dims.items()) if e > 0) or "1"
    den = "*".join(d if e == -1 else f"{d}^{-e}" for d, e in sorted(dims.items()) if e < 0)
    return f"{num}/{den}" if den else num


class Q:
    """A number with units. Stored internally in base units (seconds, bytes, counts)."""

    def __init__(self, value: float, units: str = "", _dims: dict[str, int] | None = None, _base: bool = False):
        if _base:
            self.value, self.dims = float(value), dict(_dims or {})
        else:
            factor, dims = _parse_units(units)
            self.value, self.dims = float(value) * factor, dims

    def to(self, units: str) -> float:
        """The value in `units`; raises ValueError if the dimensions differ."""
        factor, dims = _parse_units(units)
        if dims != self.dims:
            raise ValueError(f"cannot convert {_fmt_dims(self.dims)} to {_fmt_dims(dims)}")
        return self.value / factor

    def fmt(self, units: str, digits: int = 3) -> str:
        return f"{self.to(units):.{digits}g} {units}"

    def _coerce(self, other) -> "Q":
        return other if isinstance(other, Q) else Q(other, "", _dims={}, _base=True)

    def __mul__(self, other):
        o = self._coerce(other)
        dims = dict(self.dims)
        for d, e in o.dims.items():
            dims[d] = dims.get(d, 0) + e
        return Q(self.value * o.value, _dims={d: e for d, e in dims.items() if e}, _base=True)

    __rmul__ = __mul__

    def __truediv__(self, other):
        o = self._coerce(other)
        return self * Q(1.0 / o.value, _dims={d: -e for d, e in o.dims.items()}, _base=True)

    def __rtruediv__(self, other):
        return self._coerce(other) / self

    def _same(self, other) -> "Q":
        o = self._coerce(other)
        if o.dims != self.dims:
            raise ValueError(f"unit mismatch: {_fmt_dims(self.dims)} vs {_fmt_dims(o.dims)}")
        return o

    def __add__(self, other):
        return Q(self.value + self._same(other).value, _dims=self.dims, _base=True)

    __radd__ = __add__

    def __sub__(self, other):
        return Q(self.value - self._same(other).value, _dims=self.dims, _base=True)

    def __lt__(self, other):
        return self.value < self._same(other).value

    def __le__(self, other):
        return self.value <= self._same(other).value

    def __repr__(self) -> str:
        return f"Q({self.value:g} base, {_fmt_dims(self.dims)})"


# ---------------------------------------------------------------------------
# Arithmetic building blocks
# ---------------------------------------------------------------------------


def round_sig(x: float, sig: int = 2) -> float:
    """Round to `sig` significant figures: estimates should not claim more precision than their inputs."""
    if x == 0:
        return 0.0
    return round(x, sig - 1 - int(math.floor(math.log10(abs(x)))))


def average_rate(total: Q, period: Q) -> Q:
    """Average rate: a count (for example 20e6 'req') over a time period (1 'day')."""
    return total / period


def peak_rate(avg: Q, peak_factor: float) -> Q:
    """Peak rate as a multiple of the average (traffic is rarely flat)."""
    return avg * peak_factor


def storage_needed(records_per_day: Q, bytes_per_record: Q, retention: Q, replication: int = 3,
                   overhead: float = 1.0) -> Q:
    """Bytes for `retention` worth of records, times replicas and an overhead
    factor (indexes, compression headroom, free space)."""
    return records_per_day * retention * bytes_per_record * replication * overhead


def littles_law(arrival_rate: Q, time_in_system: Q) -> Q:
    """L = lambda * W: average number of requests in flight (Little 1961)."""
    return arrival_rate * time_in_system


def servers_needed(peak: Q, per_server: Q, max_utilization: float = 0.6, spare: int = 1) -> int:
    """Machines for `peak` load when each machine should run at most
    `max_utilization` of its measured capacity, plus `spare` extra for failures."""
    if not 0 < max_utilization <= 1:
        raise ValueError("max_utilization must be in (0, 1]")
    return math.ceil(peak.to("req/s") / (per_server.to("req/s") * max_utilization)) + spare


def downtime_budget(availability: float, period: Q) -> Q:
    """Allowed downtime in `period` at the given availability."""
    return period * (1.0 - availability)


# ---------------------------------------------------------------------------
# Why headroom: a single-server queue
# ---------------------------------------------------------------------------


def mm1_mean_response(arrival_rate: float, service_rate: float) -> float:
    """Mean time in system of an M/M/1 queue (Poisson arrivals, exponential
    service, one server, first come first served): W = 1 / (mu - lambda)."""
    if arrival_rate >= service_rate:
        return math.inf
    return 1.0 / (service_rate - arrival_rate)


def mm1_response_percentile(arrival_rate: float, service_rate: float, p: float) -> float:
    """In M/M/1 the response time is exponential with rate mu - lambda, so the
    p-quantile (p in (0, 1)) is -ln(1 - p) / (mu - lambda)."""
    if arrival_rate >= service_rate:
        return math.inf
    return -math.log(1.0 - p) / (service_rate - arrival_rate)


def simulate_mm1(arrival_rate: float, service_rate: float, n: int, seed: int = 0) -> np.ndarray:
    """Response times of n customers through one FIFO server (Lindley recursion:
    each customer starts when it has arrived and the previous one has finished)."""
    rng = np.random.default_rng(seed)
    arrivals = np.cumsum(rng.exponential(1.0 / arrival_rate, n))
    service = rng.exponential(1.0 / service_rate, n)
    out = np.empty(n)
    free_at = 0.0
    for i in range(n):
        start = max(arrivals[i], free_at)
        free_at = start + service[i]
        out[i] = free_at - arrivals[i]
    return out


# ---------------------------------------------------------------------------
# Caches on a skewed workload
# ---------------------------------------------------------------------------


def zipf_cache_hit_rate(n_items: int, cache_items: int, exponent: float = 1.0) -> float:
    """Hit rate of a cache that holds the `cache_items` most popular of `n_items`
    under a Zipf(exponent) workload: the share of traffic those items carry."""
    w = 1.0 / np.arange(1, n_items + 1) ** exponent
    return float(w[:cache_items].sum() / w.sum())


def effective_latency(hit_rate: float, hit_ms: float, miss_ms: float) -> float:
    """Average latency of a cache in front of a slower store."""
    return hit_rate * hit_ms + (1 - hit_rate) * miss_ms


# ---------------------------------------------------------------------------
# A reusable workload description
# ---------------------------------------------------------------------------


@dataclass
class Workload:
    """The load parameters of one write-heavy event pipeline or read-heavy service."""

    daily_active_users: float
    events_per_user_per_day: float
    bytes_per_event: float
    peak_factor: float = 3.0
    retention_days: float = 90.0
    replication: int = 3
    storage_overhead: float = 1.3

    def events_per_day(self) -> Q:
        return Q(self.daily_active_users * self.events_per_user_per_day, "event/day")

    def avg_rate(self) -> Q:
        return average_rate(Q(self.daily_active_users * self.events_per_user_per_day, "event"), Q(1, "day"))

    def peak(self) -> Q:
        return peak_rate(self.avg_rate(), self.peak_factor)

    def ingest_bandwidth(self) -> Q:
        return self.peak() * Q(self.bytes_per_event, "B/event")

    def storage(self) -> Q:
        return storage_needed(self.events_per_day(), Q(self.bytes_per_event, "B/event"),
                              Q(self.retention_days, "day"), self.replication, self.storage_overhead)

    def report(self) -> dict[str, float]:
        """The headline numbers, rounded to two significant figures."""
        return {
            "events_per_day": round_sig(self.events_per_day().to("event/day"), 2),
            "avg_events_per_s": round_sig(self.avg_rate().to("event/s"), 2),
            "peak_events_per_s": round_sig(self.peak().to("event/s"), 2),
            "peak_MB_per_s": round_sig(self.ingest_bandwidth().to("MB/s"), 2),
            "raw_TB_per_day": round_sig((self.events_per_day() * Q(self.bytes_per_event, "B/event")).to("TB/day"), 2),
            "stored_TB": round_sig(self.storage().to("TB"), 2),
        }
