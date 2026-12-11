"""Reference solutions for the chapter 5.8 exercises.

Exercise 1 (decomposability).
  sum, count, min, max   decomposable: the summary is the value itself.
  mean                   decomposable with the pair (count, sum); NOT with the part's mean alone.
  variance, std          decomposable with (count, mean, M2), see StreamStats.merge.
  median, p99            not decomposable exactly: the median of the medians of parts is
                         not the median of the whole. Use a sort, or an approximate sketch.
  distinct count         not decomposable exactly: parts overlap. Sketches (HyperLogLog) merge approximately.
  top-3 values           decomposable: keep the top 3 of each part, merge, keep the top 3.
Merge of two means: (n1 * m1 + n2 * m2) / (n1 + n2).
"""
from __future__ import annotations

import heapq
import tempfile
from pathlib import Path
from typing import Iterable

import numpy as np

from bigdata_tools import mini_mapreduce


def streaming_min_max_mean(batches: Iterable[np.ndarray]) -> tuple[float, float, float]:
    """One pass over arrays: global minimum, maximum and mean, holding one batch at a time."""
    lo, hi, total, count = float("inf"), float("-inf"), 0.0, 0
    for b in batches:
        b = np.asarray(b, dtype=float)
        if len(b) == 0:
            continue
        lo, hi = min(lo, float(b.min())), max(hi, float(b.max()))
        total += float(b.sum())
        count += len(b)
    return lo, hi, total / count


TOP3_SQL = """
SELECT country, user_id, total
FROM (
    SELECT country, user_id, sum(amount) AS total,
           row_number() OVER (PARTITION BY country ORDER BY sum(amount) DESC, user_id) AS rk
    FROM {source}
    GROUP BY country, user_id
)
WHERE rk <= 3
ORDER BY country, rk
"""


def mean_by_key_mapreduce(pairs: list[tuple[str, float]], n_mappers: int = 4, n_reducers: int = 3,
                          combine: bool = True) -> dict[str, float]:
    """Average value per key, safe to combine: each value is mapped to (1, value)
    and the reducer adds counts and sums; the division happens at the very end."""
    result, _ = mini_mapreduce(
        pairs, n_mappers, n_reducers,
        map_fn=lambda kv: [(kv[0], (1, kv[1]))],
        reduce_fn=lambda vs: (sum(v[0] for v in vs), sum(v[1] for v in vs)),
        combine=combine)
    return {k: s / n for k, (n, s) in result.items()}


def average_of_averages(pairs: list[tuple[str, float]], boundaries: list[int]) -> dict[str, float]:
    """The wrong way: the data is cut at `boundaries` into contiguous chunks (one per
    mapper), each mapper averages locally, and the reducer averages the averages."""
    cuts = [0, *boundaries, len(pairs)]
    per_mapper: dict[str, list[float]] = {}
    for lo, hi in zip(cuts, cuts[1:]):
        local: dict[str, list[float]] = {}
        for k, v in pairs[lo:hi]:
            local.setdefault(k, []).append(v)
        for k, vs in local.items():
            per_mapper.setdefault(k, []).append(sum(vs) / len(vs))
    return {k: sum(ms) / len(ms) for k, ms in per_mapper.items()}


def external_sort(values: Iterable[float], run_size: int, workdir: str | Path | None = None,
                  read_block: int = 1024) -> np.ndarray:
    """Sort more numbers than `run_size` allows in memory.

    Phase 1: read `run_size` values at a time, sort them, write the run to disk.
    Phase 2: k-way merge of the runs with a heap, reading each run in small blocks, so
    memory use is about run_size (phase 1) and k * read_block (phase 2).
    The merged output is collected in an array here so that it can be compared with
    np.sort; a real implementation would stream it to a file.
    """
    tmp = tempfile.TemporaryDirectory(dir=workdir)
    run_paths: list[Path] = []
    buf: list[float] = []

    def flush():
        if buf:
            p = Path(tmp.name) / f"run{len(run_paths)}.npy"
            np.save(p, np.sort(np.array(buf)))
            run_paths.append(p)
            buf.clear()

    for v in values:
        buf.append(v)
        if len(buf) >= run_size:
            flush()
    flush()

    def read_run(path: Path):
        arr = np.load(path, mmap_mode="r")
        for start in range(0, len(arr), read_block):
            yield from (float(x) for x in arr[start:start + read_block])

    out = list(heapq.merge(*(read_run(p) for p in run_paths)))
    tmp.cleanup()
    return np.array(out)
