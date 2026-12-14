"""Choosing one answer among n samples: score rules and first-valid-response latency (chapter 12.16, Step 9)."""
from __future__ import annotations

from dataclasses import dataclass
from math import comb

import numpy as np


@dataclass
class Candidate:
    correct: bool
    length: int          # tokens
    token_logprob: float  # mean log-probability per token
    valid: bool = True

    @property
    def total_logprob(self) -> float:
        return self.length * self.token_logprob


def make_candidates(n: int, p_correct: float, rng: np.random.Generator,
                    mu_correct: float = -0.7, mu_wrong: float = -0.9, sd: float = 0.15) -> list[Candidate]:
    """n samples. Lengths are 5 to 15 tokens whatever the correctness; correct samples have a slightly
    higher mean per-token log-probability (that is the only signal)."""
    out = []
    for _ in range(n):
        ok = bool(rng.random() < p_correct)
        out.append(Candidate(ok, int(rng.integers(5, 16)), float(rng.normal(mu_correct if ok else mu_wrong, sd))))
    return out


def select_by_total(cands: list[Candidate]) -> Candidate:
    """Highest total log-probability: every extra token adds a negative number, so short answers win."""
    return max(cands, key=lambda c: c.total_logprob)


def select_by_mean(cands: list[Candidate]) -> Candidate:
    """Highest average log-probability per token (length-normalised)."""
    return max(cands, key=lambda c: c.token_logprob)


def select_shortest_valid(cands: list[Candidate]) -> Candidate:
    valid = [c for c in cands if c.valid] or cands
    return min(valid, key=lambda c: c.length)


def selection_accuracy(selector, n: int, p_correct: float, trials: int, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    return sum(selector(make_candidates(n, p_correct, rng)).correct for _ in range(trials)) / trials


# ---- first valid response among n parallel samples ----

def expected_first_valid_exponential(n: int, v: float, mean_latency: float) -> float:
    """E[time of the earliest valid response | at least one of n samples is valid].

    Each sample is valid with probability v, independent of its latency, which is exponential with
    the given mean. P(no valid response by t) = (1 - v F(t))^n, and integrating gives
        E[T; some valid] = m * sum_{k=1..n} C(n,k) (1-v)^(n-k) v^k / k,   P(some valid) = 1 - (1-v)^n.
    """
    some_valid = 1.0 - (1.0 - v) ** n
    if some_valid == 0.0:
        return float("inf")
    total = sum(comb(n, k) * (1 - v) ** (n - k) * v ** k / k for k in range(1, n + 1))
    return mean_latency * total / some_valid


def simulate_first_valid(n: int, v: float, mean_latency: float, trials: int, seed: int = 0) -> float:
    """Monte Carlo estimate of the same quantity, ignoring trials where no sample is valid."""
    rng = np.random.default_rng(seed)
    lat = rng.exponential(mean_latency, size=(trials, n))
    ok = rng.random((trials, n)) < v
    lat = np.where(ok, lat, np.inf)
    first = lat.min(axis=1)
    return float(first[np.isfinite(first)].mean())
