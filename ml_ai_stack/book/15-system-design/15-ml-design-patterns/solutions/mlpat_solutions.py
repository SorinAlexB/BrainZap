"""Solutions to the exercises of chapter 15.15. Written answers are in the docstrings."""
from __future__ import annotations

import numpy as np

from mlpat_representation import stable_hash
from mlpat_reproducibility import FeatureStore


def buckets_needed(n_values: int, max_collision: float) -> int:
    """Exercise 1: smallest B with 1 - (1 - 1/B)^(n-1) <= max_collision.

    Solving gives B >= 1 / (1 - (1 - max_collision)^(1/(n-1))). For 1000 values and a 5% collision
    chance per value, about 19,500 buckets: roughly 20 buckets per value.
    """
    b = 1.0 / (1.0 - (1.0 - max_collision) ** (1.0 / (n_values - 1)))
    return int(np.ceil(b))


def cross_column_count(cardinalities: list[int]) -> int:
    """Exercise 2: columns of the full cross of several categorical features (the product).

    Crossing features with 24 hours, 7 weekdays and 50 regions gives 8,400 columns.
    """
    out = 1
    for c in cardinalities:
        out *= c
    return out


def prior_corrected_probability(p: float, train_rate: float, true_rate: float) -> float:
    """Exercise 3: a model trained at a 50% positive rate says 0.8; the true rate is 1%. The answer is about 0.039.

    odds 4 * (0.01/0.99) / (0.5/0.5) = 0.0404, probability 0.0388.
    """
    odds = p / (1 - p) * (true_rate / (1 - true_rate)) / (train_rate / (1 - train_rate))
    return odds / (1 + odds)


def split_fractions(keys: list[str], train: int = 80, val: int = 10) -> dict[str, float]:
    """Exercise 4: shares of keys that fall into each split under a hash split with the given percentages."""
    from mlpat_reproducibility import split_of
    names = [split_of(k, train, val) for k in keys]
    return {s: names.count(s) / len(names) for s in ("train", "val", "test")}


def point_in_time_join(store: FeatureStore, events: list[tuple[str, float]]) -> list[float | None]:
    """Exercise 5: for each (entity, event time) return the feature value known at that time."""
    return [store.as_of(e, t) for e, t in events]


def stable_across_processes() -> bool:
    """Exercise 6 (written): stable_hash('abc', 1000) is a fixed number (it uses BLAKE2b), unlike hash('abc').

    The test checks the value in a subprocess with a different PYTHONHASHSEED.
    """
    import subprocess
    import sys
    code = "from mlpat_representation import stable_hash; print(stable_hash('abc', 1000))"
    outs = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                           env={"PYTHONHASHSEED": str(s), "PYTHONPATH": ":".join(sys.path)}).stdout.strip()
            for s in (1, 2)}
    return len(outs) == 1 and outs == {str(stable_hash("abc", 1000))}
