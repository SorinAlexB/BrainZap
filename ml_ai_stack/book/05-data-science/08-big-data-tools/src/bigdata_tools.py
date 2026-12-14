"""Out-of-core and distributed-style data processing, built from small parts.

- `make_event_data` / `write_partitioned`: a synthetic event table written as
  hive-partitioned Parquet.
- `StreamStats`: mean and variance of a stream, mergeable across chunks (Chan et al.).
- `grouped_stats_streaming`: per-group statistics from record batches, one batch in memory.
- `mini_mapreduce`: a single-process model of map, combine, shuffle and reduce.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pyarrow as pa
import pyarrow.dataset as ds

COUNTRIES = ["DE", "ES", "FR", "IT", "PT"]
COUNTRY_WEIGHTS = [0.30, 0.20, 0.25, 0.15, 0.10]
N_DAYS = 8


def make_event_data(n: int = 2_000_000, seed: int = 0) -> pa.Table:
    """A table of n events over 8 days: date, country, user_id, amount, latency_ms, status."""
    rng = np.random.default_rng(seed)
    day = rng.integers(0, N_DAYS, n)
    country = rng.choice(len(COUNTRIES), size=n, p=COUNTRY_WEIGHTS)
    amount = np.round(rng.lognormal(mean=3.0 + 0.1 * country, sigma=0.8, size=n), 2)
    latency = rng.gamma(shape=2.0, scale=40.0, size=n)
    status = np.where(rng.random(n) < 0.03, "error", "ok")
    base = np.datetime64("2024-01-01")
    return pa.table({
        "event_date": pa.array(base + day.astype("timedelta64[D]"), type=pa.date32()),
        "country": pa.array(np.array(COUNTRIES)[country]),
        "user_id": pa.array(rng.integers(0, 200_000, n)),
        "amount": pa.array(amount),
        "latency_ms": pa.array(latency),
        "status": pa.array(status),
    })


def write_partitioned(table: pa.Table, root: str | Path, columns: list[str],
                      row_group_rows: int = 250_000) -> None:
    """Write `table` as hive-partitioned Parquet: root/col=value/.../part-0.parquet."""
    ds.write_dataset(table, str(root), format="parquet", partitioning=columns,
                     partitioning_flavor="hive", min_rows_per_group=row_group_rows // 2, max_rows_per_group=row_group_rows,
                     existing_data_behavior="overwrite_or_ignore")


# ---------------------------------------------------------------------------
# Mergeable statistics
# ---------------------------------------------------------------------------

@dataclass
class StreamStats:
    """Count, mean and sum of squared deviations M2 of the values seen so far.

    Two summaries combine exactly (Chan, Golub & LeVeque 1979):
        n = na + nb
        mean = (na * mean_a + nb * mean_b) / n
        M2 = M2_a + M2_b + (mean_b - mean_a)^2 * na * nb / n
    so the work can be split across batches, files or machines.
    """
    n: int = 0
    mean: float = 0.0
    m2: float = 0.0

    @staticmethod
    def of(values: np.ndarray) -> "StreamStats":
        values = np.asarray(values, dtype=float)
        if len(values) == 0:
            return StreamStats()
        m = float(values.mean())
        return StreamStats(len(values), m, float(((values - m) ** 2).sum()))

    def merge(self, other: "StreamStats") -> "StreamStats":
        if self.n == 0:
            return StreamStats(other.n, other.mean, other.m2)
        if other.n == 0:
            return StreamStats(self.n, self.mean, self.m2)
        n = self.n + other.n
        delta = other.mean - self.mean
        return StreamStats(n, self.mean + delta * other.n / n,
                           self.m2 + other.m2 + delta * delta * self.n * other.n / n)

    def variance(self, ddof: int = 1) -> float:
        return self.m2 / (self.n - ddof)


def grouped_stats_streaming(batches: Iterable[pa.RecordBatch], key: str, value: str) -> dict[str, StreamStats]:
    """Per-key StreamStats, reading one record batch at a time."""
    out: dict[str, StreamStats] = {}
    for batch in batches:
        keys = batch.column(key).to_numpy(zero_copy_only=False)
        vals = batch.column(value).to_numpy(zero_copy_only=False)
        for k in np.unique(keys):
            out[k] = out.get(k, StreamStats()).merge(StreamStats.of(vals[keys == k]))
    return out


# ---------------------------------------------------------------------------
# A model of MapReduce / Spark's wide transformation
# ---------------------------------------------------------------------------

def stable_hash(key) -> int:
    """A hash that does not change between runs (Python's built-in str hash is salted)."""
    return zlib.crc32(str(key).encode())


@dataclass
class MapReduceStats:
    emitted: int          # pairs produced by the map functions
    shuffled: int         # pairs sent across the "network" after the optional combiner
    reducer_loads: list[int]


def mini_mapreduce(records: list, n_mappers: int, n_reducers: int,
                   map_fn: Callable, reduce_fn: Callable, combine: bool = False):
    """Run map -> (combine) -> shuffle -> reduce on one machine.

    `map_fn(record)` yields (key, value) pairs; `reduce_fn(values)` merges a list of
    values into one and must be associative and commutative when `combine` is True, since
    it is then also applied to each mapper's local output before the shuffle.
    Returns (result dict, MapReduceStats).
    """
    chunks = [records[i::n_mappers] for i in range(n_mappers)]
    reducers: list[dict] = [dict() for _ in range(n_reducers)]
    emitted = shuffled = 0
    for chunk in chunks:
        local: dict = {}
        pairs = [kv for r in chunk for kv in map_fn(r)]
        emitted += len(pairs)
        if combine:
            for k, v in pairs:
                local.setdefault(k, []).append(v)
            pairs = [(k, reduce_fn(vs)) for k, vs in local.items()]
        shuffled += len(pairs)
        for k, v in pairs:
            reducers[stable_hash(k) % n_reducers].setdefault(k, []).append(v)
    result = {k: reduce_fn(vs) for red in reducers for k, vs in red.items()}
    loads = [sum(len(vs) for vs in red.values()) for red in reducers]
    return result, MapReduceStats(emitted, shuffled, loads)
