"""Reference solutions for the chapter 14.3 exercises.

Exercise 1 (what is missing from "acc=0.93").
A line like `acc=0.93` does not say: which data (version or digest) and which split;
which code (commit); which hyperparameters; which seed; which metric definition and
dataset (train, validation or test); which library and Python versions; which hardware.
Without those, nobody, including you in a month, can regenerate or even interpret it.
A tracker stores each of them next to the number, automatically.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from runtracker import RunRecord, config_hash


def latest_per_config(runs: Iterable[RunRecord]) -> list[RunRecord]:
    """Exercise 2. Keep only the newest run for each distinct full parameter set (seed included).

    Runs are assumed to be given oldest first (run ids increase). Order of the result
    follows the position of each group's newest run.
    """
    newest: dict[str, RunRecord] = {}
    for r in runs:
        newest[config_hash({**r.params, "__seed": r.seed})] = r   # later overwrites earlier
    kept = set(id(r) for r in newest.values())
    return [r for r in runs if id(r) in kept]


def pareto_front(rows: list[dict[str, Any]], minimize: list[str]) -> list[dict[str, Any]]:
    """Exercise 3. Rows not dominated by any other row when every key in `minimize` is minimised.

    Row a dominates row b if a is <= b on every key and < b on at least one.
    """
    def dominates(a: dict[str, Any], b: dict[str, Any]) -> bool:
        return all(a[k] <= b[k] for k in minimize) and any(a[k] < b[k] for k in minimize)

    return [b for b in rows if not any(dominates(a, b) for a in rows if a is not b)]


def win_rate(a: list[float], b: list[float]) -> float:
    """Exercise 4. P(a < b) for a random pair, ties counting one half; lower is better for `a`.

    Equals U / (len(a) * len(b)) where U comes from `scipy.stats.mannwhitneyu(b, a)`:
    scipy's U counts pairs where its first sample is larger (ties one half), so the
    arguments are flipped to count pairs where `a` is smaller. A value near 0.5 means the two
    sets of seeds overlap completely.
    """
    wins = sum((x < y) + 0.5 * (x == y) for x in a for y in b)
    return wins / (len(a) * len(b))


def read_metrics_tolerant(path: str | Path) -> list[dict[str, Any]]:
    """Exercise 5. Read a metrics.jsonl file after a crash.

    A truncated final line (no newline, invalid JSON) is skipped, because a process that
    died while appending leaves exactly that. An invalid line anywhere else means the
    file is corrupt, and raises ValueError.
    """
    text = Path(path).read_text()
    lines = text.split("\n")
    rows = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as e:
            is_last_partial = i == len(lines) - 1 and not text.endswith("\n")
            if is_last_partial:
                break
            raise ValueError(f"corrupt metrics line {i + 1}") from e
    return rows


# Exercise 4, follow-up. Validation losses over seeds 0-4 in the chapter sweep:
#   lr=0.5: 0.2394 0.2695 0.2494 0.2510 0.2334
#   lr=2.0: 0.1924 1.2585 0.2598 0.2129 0.1846
# win_rate(lr2, lr05) = 0.64: lr=2.0 has the lower loss in 16 of the 25 pairs, so by this
# measure it ranks above lr=0.5, while its mean loss (0.4216) is far worse than 0.2486.
# One catastrophic seed dominates the mean and barely moves a rank statistic. Neither
# number alone is the answer: the win rate describes the typical run, the mean (and the
# spread) describes the risk. If a run that blows up is unacceptable, pick lr=0.5.
