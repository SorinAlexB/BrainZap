"""Solutions to the exercises of chapter 15.21 (tested in tests/test_mlpat_repro.py)."""
from __future__ import annotations

import numpy as np

from mlpat_windowed import Welford


def expected_checkpoints(total_examples: int, ckpt_every: int) -> int:
    """Exercise 1: checkpoints written by a run of `total_examples` examples, one per `ckpt_every`."""
    return total_examples // ckpt_every


def steps_for(total_examples: int, batch_size: int) -> int:
    """Exercise 1: optimiser steps for the same run (the last batch may be smaller)."""
    return -(-total_examples // batch_size)


def lyapunov_logistic(r: float, n: int = 5000, x0: float = 0.3, burn: int = 100) -> float:
    """Exercise 2: average of ln |r (1 - 2x)| along an orbit of the logistic map after a burn-in."""
    x, acc = x0, 0.0
    for i in range(n + burn):
        x = r * x * (1 - x)
        if i >= burn:
            acc += np.log(abs(r * (1 - 2 * x)))
    return acc / n


def sampled_and_train_share(hashes: np.ndarray, a: int = 70, b: int = 10, train_below: int = 8) -> tuple[float, float]:
    """Exercise 3: with the two-modulus recipe `h % a == 0` then `h % b < train_below`, return
    (share sampled, share of the sampled rows that are train). For a = 70, b = 10 the second is 1.0."""
    sampled = hashes[hashes % a == 0]
    return len(sampled) / len(hashes), float(np.mean(sampled % b < train_below))


def bridge_vector(counts: dict[str, int], candidates: tuple[str, ...]) -> dict[str, float]:
    """Exercise 4: distribution over the `candidates` among new values, from new-data counts of every new category."""
    total = sum(counts.get(c, 0) for c in candidates)
    return {c: counts.get(c, 0) / total for c in candidates}


def merged_variance(parts: list[np.ndarray], ddof: int = 1) -> float:
    """Exercise 5: variance of the concatenation of `parts`, from one Welford accumulator per part, merged."""
    acc = Welford()
    for p in parts:
        w = Welford()
        for v in p:
            w.update(float(v))
        acc = acc.merge(w)
    return acc.variance(ddof)


def naive_error(offset: float, n: int = 10000, seed: int = 0) -> float:
    """Exercise 6: absolute error of the running-sum variance on n standard normal values shifted by `offset`."""
    from mlpat_windowed import naive_variance_from_sums
    x = offset + np.random.default_rng(seed).normal(size=n)
    return abs(naive_variance_from_sums(x) - float(np.var(x)))
