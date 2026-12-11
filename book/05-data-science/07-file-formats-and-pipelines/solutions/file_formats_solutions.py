"""Reference solutions for the chapter 5.7 exercises.

Exercise 1. ceil(log2 k): 2 -> 1 bit, 5 -> 3 bits, 256 -> 8 bits, 257 -> 9 bits.
300 distinct values need 9 bits, so 10,000,000 codes take 90,000,000 bits = 11.25 MB,
plus the dictionary itself (300 strings, negligible).

Exercise 2. Sort by (country, ts). Within one country the rows are in time order, so a
query for one country and one week touches only the few row groups where that country's
rows for that week live. Sorted by (ts, country), every row group spans all countries,
so the country filter skips nothing and only the date filter helps. The price: a query
over all countries for one week must now read a slice from each country's region of the
file, and time-ordered appends are harder (new data must be merged into each country's
section, or written as new files).
"""
from __future__ import annotations

import io

import pandas as pd


def csv_roundtrip_damage(df: pd.DataFrame) -> list[str]:
    """Columns whose dtype or values change after df -> CSV -> pd.read_csv with default options."""
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    back = pd.read_csv(buf)
    damaged = []
    for c in df.columns:
        if str(back[c].dtype) != str(df[c].dtype) or not back[c].equals(df[c]):
            damaged.append(c)
    return sorted(damaged)


def delta_encode(values: list[int]) -> tuple[int, list[int]]:
    """First value plus consecutive differences."""
    if not values:
        raise ValueError("empty input")
    return values[0], [b - a for a, b in zip(values, values[1:])]


def delta_decode(first: int, deltas: list[int]) -> list[int]:
    """Inverse of delta_encode: running sum."""
    out = [first]
    for d in deltas:
        out.append(out[-1] + d)
    return out


def execution_waves(deps: dict[str, set[str]]) -> list[set[str]]:
    """Group tasks into waves; every task's dependencies lie in earlier waves."""
    remaining = {k: set(v) for k, v in deps.items()}
    for v in deps.values():                                   # dependencies that are not keys
        for d in v:
            remaining.setdefault(d, set())
    waves: list[set[str]] = []
    done: set[str] = set()
    while remaining:
        wave = {t for t, d in remaining.items() if d <= done}
        if not wave:
            raise ValueError("dependency cycle among: " + ", ".join(sorted(remaining)))
        waves.append(wave)
        done |= wave
        for t in wave:
            del remaining[t]
    return waves
