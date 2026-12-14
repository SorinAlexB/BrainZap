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

Exercise 3 (memory layout). `a` and its Fortran-order copy hold the same
numbers; only the strides differ (C order: row stride 8n bytes, element stride
8; F order: the other way round). A reduction along the contiguous axis reads
each 64-byte cache line completely one after another, which suits SIMD and
hardware prefetching; along the other axis consecutive elements are n * 8
bytes apart. So what changes when the layout changes is which axis is the
fast one. The size of the effect depends on the machine and on whether the
touched cache lines stay cached: on an array much larger than the cache it is
large, on a modest array with big caches it can be small (measure it, do not
assume it). NumPy's own `a.sum(axis=0)` on a C-order array adds whole rows into
an accumulator, so it avoids most of the penalty; a Python loop over columns
adds the interpreter overhead of n separate calls on top.

Exercise 4. From S = 1 / ((1 - p) + p / N): 1/S = 1 - p (1 - 1/N), so
p = (1 - 1/S) / (1 - 1/N). For S = 3.2, N = 4: p = 0.6875 / 0.75 ~ 0.9167.
On 64 cores: 1 / (0.0833 + 0.9167 / 64) ~ 10.2x; the limit is 1 / (1 - p) = 12x.

Exercise 5 (bandwidth). `x + y` for float64 arrays of length n reads 2 * 8n
bytes and writes 8n bytes: 24n bytes in total, so GB/s = 24n / t / 1e9. While
the three arrays fit in a cache the rate is high; once 24n bytes exceed the
last-level cache, every pass streams from DRAM and the rate falls to the DRAM
bandwidth (tens of GB/s on a desktop). Adding two numbers needs 1 FLOP per 24
bytes moved, which is why such operations are memory-bound.
"""
from __future__ import annotations

import time
from typing import Iterable

import numpy as np


def wrap_uint(n: int, bits: int = 8) -> int:
    """Value stored after writing n into a `bits`-wide unsigned integer."""
    return n % 2**bits


def layout_times(n: int = 2000, repeats: int = 3) -> dict[str, float]:
    """Seconds to sum an n x n array along each axis, for C order and F order."""
    rng = np.random.default_rng(0)
    c_order = rng.random((n, n))
    f_order = np.asfortranarray(c_order)         # same numbers, different strides

    def best(f) -> float:
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            f()
            times.append(time.perf_counter() - t0)
        return min(times)

    return {
        "C axis=1": best(lambda: c_order.sum(axis=1)),
        "C axis=0": best(lambda: c_order.sum(axis=0)),
        "F axis=1": best(lambda: f_order.sum(axis=1)),
        "F axis=0": best(lambda: f_order.sum(axis=0)),
        "C python column loop": best(lambda: [c_order[:, j].sum() for j in range(n)]),
        "F python column loop": best(lambda: [f_order[:, j].sum() for j in range(n)]),
    }


def add_bandwidth_gbps(n: int, seconds: float) -> float:
    """GB/s moved by `x + y` on float64 arrays of length n: 24 n bytes in `seconds`."""
    if n < 1 or seconds <= 0:
        raise ValueError("need n >= 1 and seconds > 0")
    return 24 * n / seconds / 1e9


def measure_add_bandwidth(sizes: Iterable[int], repeats: int = 5) -> list[float]:
    """Measured GB/s of `x + y` for each array length in `sizes`."""
    out = []
    for n in sizes:
        x, y = np.ones(n), np.ones(n)
        best = float("inf")
        for _ in range(repeats):
            t0 = time.perf_counter()
            x + y
            best = min(best, time.perf_counter() - t0)
        out.append(add_bandwidth_gbps(n, best))
    return out


def parallel_fraction(speedup: float, workers: int) -> float:
    """Solve Amdahl's law S = 1 / ((1-p) + p/N) for p."""
    if workers <= 1:
        raise ValueError("need workers > 1")
    return (1 - 1 / speedup) / (1 - 1 / workers)
