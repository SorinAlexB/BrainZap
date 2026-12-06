"""Solutions to the exercises of chapter 15.22 (tested in tests/test_mlpat_serving.py)."""
from __future__ import annotations

import math

import numpy as np

from mlpat_contract import Contract, breaking_changes


def positional_join_ok_probability(n_shards: int) -> float:
    """Exercise 1: chance that n shards finishing in uniformly random order all land in their original place."""
    return 1.0 / math.factorial(n_shards)


def expected_fixed_points(n_shards: int) -> float:
    """Exercise 1: expected number of shards that finish in their original place under a random order (always 1)."""
    return 1.0


def weekly_noise(accuracy: float, n: int) -> float:
    """Exercise 2: standard deviation of an accuracy measured on n labelled predictions."""
    return math.sqrt(accuracy * (1 - accuracy) / n)


def false_alarm_probability(tolerance: float, accuracy: float, n: int, weeks: int = 52) -> float:
    """Exercise 2: chance of at least one false alarm in `weeks` weeks with no drift, using a normal approximation."""
    sd = weekly_noise(accuracy, n)
    per_week = 0.5 * math.erfc(tolerance / sd / math.sqrt(2))          # P(Z < -tolerance / sd)
    return 1 - (1 - per_week) ** weeks


def expected_observed_rate(q: float, effect: float, holdout: float) -> float:
    """Exercise 3: expected churn among flagged customers when a share `holdout` is untreated and the rest
    have their churn chance cut by the share `effect`."""
    return (1 - holdout) * (1 - effect) * q + holdout * q


def two_phase_cost(n: int, sent_fraction: float, c_device: float, c_cloud: float) -> float:
    """Exercise 4: total cost of n events when the device handles all and the cloud only the sent share."""
    return n * (c_device + sent_fraction * c_cloud)


def global_top_k_from_shards(shards: list[list[tuple[float, str]]], k: int) -> list[tuple[float, str]]:
    """Exercise 5: global top-k (score, key) pairs from per-shard lists of any length, sending only k from each."""
    import heapq
    trimmed = [heapq.nlargest(k, s) for s in shards]
    return heapq.nlargest(k, (item for s in trimmed for item in s))


def classify_change(old: Contract, new: Contract) -> str:
    """Exercise 6: 'same endpoint' when no change can break a client, otherwise 'new endpoint'."""
    return "same endpoint" if not breaking_changes(old, new) else "new endpoint"


__all__ = ["positional_join_ok_probability", "expected_fixed_points", "weekly_noise", "false_alarm_probability",
           "expected_observed_rate", "two_phase_cost", "global_top_k_from_shards", "classify_change", "np"]
