"""Chapter 5.7: why columnar files are small and fast, and a tiny pipeline runner.

Contents: a synthetic event log, dictionary and run-length encoding from scratch,
row-group pruning from Parquet statistics, atomic writes, and a DAG runner that
skips steps whose inputs have not changed.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


def make_events(n: int = 200_000, seed: int = 0) -> pd.DataFrame:
    """A synthetic click log sorted by time, with the column types that trip up CSV."""
    rng = np.random.default_rng(seed)
    start = np.datetime64("2024-01-01T00:00:00", "s")
    seconds = np.sort(rng.integers(0, 31 * 24 * 3600, n))
    return pd.DataFrame({
        "ts": (start + seconds).astype("datetime64[us]"),
        "user_id": rng.integers(1, 20_000, n),
        "country": rng.choice(["PT", "ES", "FR", "DE", "IT"], n, p=[0.4, 0.25, 0.15, 0.1, 0.1]),
        "event": rng.choice(["view", "click", "add_to_cart", "purchase"], n, p=[0.7, 0.2, 0.07, 0.03]),
        "zip": np.char.zfill(rng.integers(0, 10_000, n).astype(str), 4),   # leading zeros matter
        "value": np.round(rng.exponential(20, n), 2),
    })


def dictionary_encode(values: list) -> tuple[list, list[int]]:
    """Replace each value by its index in a list of distinct values (in order of first appearance)."""
    dictionary: list = []
    index: dict = {}
    codes = []
    for v in values:
        if v not in index:
            index[v] = len(dictionary)
            dictionary.append(v)
        codes.append(index[v])
    return dictionary, codes


def run_length_encode(values: list) -> list[tuple[object, int]]:
    """Collapse runs of equal consecutive values into (value, run length) pairs."""
    runs: list[tuple[object, int]] = []
    for v in values:
        if runs and runs[-1][0] == v:
            runs[-1] = (v, runs[-1][1] + 1)
        else:
            runs.append((v, 1))
    return runs


def run_length_decode(runs: list[tuple[object, int]]) -> list:
    """Inverse of run_length_encode."""
    return [v for v, k in runs for _ in range(k)]


def bits_needed(n_distinct: int) -> int:
    """Bits per code to store n_distinct dictionary codes (at least 1)."""
    return max(1, (n_distinct - 1).bit_length())


def row_groups_to_read(metadata, column: str, lo, hi) -> list[int]:
    """Indices of row groups whose [min, max] statistics for `column` overlap [lo, hi].

    `metadata` is a pyarrow.parquet.FileMetaData. A row group whose range lies
    entirely outside [lo, hi] cannot contain a matching row and is skipped.
    """
    col = metadata.schema.names.index(column)
    keep = []
    for i in range(metadata.num_row_groups):
        stats = metadata.row_group(i).column(col).statistics
        if stats is None or not stats.has_min_max or (stats.max >= lo and stats.min <= hi):
            keep.append(i)
    return keep


def atomic_write_bytes(path: str | Path, data: bytes) -> None:
    """Write to a temporary file in the same folder, then rename it over `path`.

    os.replace is atomic on POSIX and Windows when both paths are on the same file
    system, so a reader sees either the old file or the complete new one, never half.
    """
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def file_digest(path: str | Path) -> str:
    """SHA-256 of a file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass
class Task:
    """One pipeline step: reads `inputs`, writes `output` by calling `run(inputs, output)`."""
    name: str
    inputs: list[str]
    output: str
    run: Callable[[list[Path], Path], None]
    deps: list[str] = field(default_factory=list)


def topological_order(tasks: dict[str, Task]) -> list[str]:
    """Kahn's algorithm: repeatedly take a task whose dependencies are all done. Raises on cycles."""
    remaining = {name: set(t.deps) for name, t in tasks.items()}
    order = []
    ready = sorted(n for n, d in remaining.items() if not d)
    while ready:
        n = ready.pop(0)
        order.append(n)
        for m, d in remaining.items():
            if n in d:
                d.remove(n)
                if not d and m not in order and m not in ready:
                    ready.append(m)
        ready.sort()
    if len(order) != len(tasks):
        raise ValueError("dependency cycle among: " + ", ".join(sorted(set(tasks) - set(order))))
    return order


def run_pipeline(tasks: dict[str, Task], workdir: str | Path) -> list[str]:
    """Run tasks in dependency order, skipping any whose input hashes match the last run.

    The hashes are stored in workdir/.state.json. Returns the names of tasks that ran.
    """
    workdir = Path(workdir)
    state_file = workdir / ".state.json"
    state = json.loads(state_file.read_text()) if state_file.exists() else {}
    ran = []
    for name in topological_order(tasks):
        t = tasks[name]
        ins = [workdir / p for p in t.inputs]
        key = hashlib.sha256("".join(file_digest(p) for p in ins).encode()).hexdigest()
        out = workdir / t.output
        if state.get(name) == key and out.exists():
            continue
        t.run(ins, out)
        state[name] = key
        ran.append(name)
    atomic_write_bytes(state_file, json.dumps(state, indent=1).encode())
    return ran
