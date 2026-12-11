"""Small experiments for chapter 1.6 (How computers work).

The worker functions live in a module, not in the notebook, so that
process pools can import them in child processes.
"""
from __future__ import annotations

import time


def to_binary(n: int, bits: int = 8) -> str:
    """Two's-complement bit string of n in a `bits`-wide integer."""
    if not -(2 ** (bits - 1)) <= n < 2 ** (bits - 1):
        raise OverflowError(f"{n} does not fit in a signed {bits}-bit integer")
    return format(n % 2**bits, f"0{bits}b")


def from_binary(s: str) -> int:
    """Inverse of to_binary: read a two's-complement bit string."""
    value = int(s, 2)
    return value - 2 ** len(s) if s[0] == "1" else value


def wrap_int(n: int, bits: int = 8) -> int:
    """What a fixed-width signed integer holds after n is stored in it (wraps around)."""
    m = n % 2**bits
    return m - 2**bits if m >= 2 ** (bits - 1) else m


def amdahl_speedup(parallel_fraction: float, workers: int) -> float:
    """Amdahl's law: speedup when a fraction p of the work is spread over N workers."""
    p = parallel_fraction
    if not 0 <= p <= 1 or workers < 1:
        raise ValueError("need 0 <= p <= 1 and workers >= 1")
    return 1.0 / ((1 - p) + p / workers)


def count_primes(bounds: tuple[int, int]) -> int:
    """Count primes in [lo, hi) by trial division: deliberately CPU-bound pure Python."""
    lo, hi = bounds
    count = 0
    for n in range(max(lo, 2), hi):
        d = 2
        while d * d <= n:
            if n % d == 0:
                break
            d += 1
        else:
            count += 1
    return count


def fake_download(seconds: float) -> float:
    """Stand-in for I/O (a network call or disk read): waits without using the CPU."""
    time.sleep(seconds)
    return seconds


def python_sum(xs) -> float:
    """Sum with a plain Python loop, one interpreted step per element."""
    total = 0.0
    for x in xs:
        total += x
    return total


def python_dot(xs, ys) -> float:
    """Dot product with a plain Python loop."""
    total = 0.0
    for x, y in zip(xs, ys):
        total += x * y
    return total
