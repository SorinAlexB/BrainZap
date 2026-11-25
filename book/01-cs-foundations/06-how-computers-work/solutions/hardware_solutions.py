"""Reference solutions for the chapter 1.6 exercises.

Exercise 1. uint8: 200 + 100 = 300, which wraps to 300 - 256 = 44. For two
uint8 images, a + b wraps before the division, so bright pixels come out dark.
Convert first: (a.astype(np.uint16) + b) // 2, or a.astype(np.float32).

Exercise 2 (written), 10^7 random reads:
(a) DRAM, ~100 ns each: 10^7 * 1e-7 s = about 1 s.
(b) NVMe SSD, ~100 us each (one at a time): about 1,000 s, roughly 17 minutes.
    SSDs serve many requests in parallel, so a loader with many requests in
    flight does much better.
(c) Disk, ~10 ms per seek: about 10^5 s, more than a day.
A data loader should therefore read data in large sequential blocks
(shards of many examples, e.g. WebDataset tar files or Parquet row groups),
shuffle within a buffer in memory, and keep many reads in flight.

Exercise 3. Rounding: ||x||^2 + ||y||^2 - 2 x.y subtracts nearly equal numbers
when x is close to y (catastrophic cancellation, chapter 1.7), which can leave
values like -1e-15. Clip with np.maximum(d, 0).

Exercise 4. From S = 1 / ((1 - p) + p / N): 1/S = 1 - p (1 - 1/N), so
p = (1 - 1/S) / (1 - 1/N). For S = 3.2, N = 4: p = 0.6875 / 0.75 ~ 0.9167.
On 64 cores: 1 / (0.0833 + 0.9167 / 64) ~ 10.2x; the limit is 1 / (1 - p) = 12x.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np


def wrap_uint(n: int, bits: int = 8) -> int:
    """Value stored after writing n into a `bits`-wide unsigned integer."""
    return n % 2**bits


def pairwise_sq_dists(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Squared Euclidean distances between rows of X (n, d) and Y (m, d): shape (n, m)."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    xx = np.sum(X * X, axis=1)[:, None]      # (n, 1)
    yy = np.sum(Y * Y, axis=1)[None, :]      # (1, m)
    d = xx + yy - 2.0 * (X @ Y.T)            # broadcasting builds (n, m)
    return np.maximum(d, 0.0)


def pairwise_sq_dists_loop(X, Y) -> np.ndarray:
    """Reference version with two Python loops."""
    out = np.empty((len(X), len(Y)))
    for i, x in enumerate(X):
        for j, y in enumerate(Y):
            out[i, j] = sum((a - b) ** 2 for a, b in zip(x, y))
    return out


def parallel_fraction(speedup: float, workers: int) -> float:
    """Solve Amdahl's law S = 1 / ((1-p) + p/N) for p."""
    if workers <= 1:
        raise ValueError("need workers > 1")
    return (1 - 1 / speedup) / (1 - 1 / workers)


Stats = tuple[int, float, float]   # (count, mean, M2 = sum of squared deviations)


def chunk_stats(x: np.ndarray) -> Stats:
    """Summary of one chunk."""
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return 0, 0.0, 0.0
    m = float(x.mean())
    return int(x.size), m, float(np.sum((x - m) ** 2))


def combine_mean_var(a: Stats, b: Stats) -> Stats:
    """Merge two summaries (Chan, Golub and LeVeque's pairwise update)."""
    na, ma, m2a = a
    nb, mb, m2b = b
    n = na + nb
    if n == 0:
        return 0, 0.0, 0.0
    delta = mb - ma
    mean = ma + delta * nb / n
    m2 = m2a + m2b + delta**2 * na * nb / n
    return n, mean, m2


def chunked_mean_var(chunks: Iterable[np.ndarray]) -> tuple[float, float]:
    """Mean and population variance of all chunks together, in one pass."""
    total: Stats = (0, 0.0, 0.0)
    for c in chunks:
        total = combine_mean_var(total, chunk_stats(c))
    n, mean, m2 = total
    if n == 0:
        raise ValueError("no data")
    return mean, m2 / n
