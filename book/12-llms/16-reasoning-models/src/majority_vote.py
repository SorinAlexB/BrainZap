"""Self-consistency and best-of-n with a simulated noisy solver (chapter 12.16).

The solver is a distribution over K possible final answers; answer 0 is the
correct one. Drawing n samples and returning the most common answer (the
plurality, ties broken uniformly at random) is "majority voting". Everything
here is computed two ways: exactly, by summing over all possible count vectors,
and by Monte Carlo simulation.
"""
from __future__ import annotations

from math import comb, factorial
from typing import Iterator

import numpy as np


def answer_probs(p: float, k: int, concentration: float = 0.0) -> np.ndarray:
    """Probabilities of K answers: the correct one (index 0) has probability p.

    The remaining 1 - p is spread over the K - 1 wrong answers. With
    concentration 0 the spread is uniform (independent, scattered mistakes). With
    concentration 1, all of it sits on one wrong answer (a systematic mistake).
    Values in between mix the two.
    """
    if k < 2 or not 0.0 <= p <= 1.0 or not 0.0 <= concentration <= 1.0:
        raise ValueError("need k >= 2, 0 <= p <= 1, 0 <= concentration <= 1")
    wrong = np.full(k - 1, (1.0 - p) / (k - 1))
    peaked = np.zeros(k - 1)
    peaked[0] = 1.0 - p
    return np.concatenate([[p], (1 - concentration) * wrong + concentration * peaked])


def compositions(n: int, parts: int) -> Iterator[tuple[int, ...]]:
    """All ways to write n as an ordered sum of `parts` non-negative integers."""
    if parts == 1:
        yield (n,)
        return
    for first in range(n + 1):
        for rest in compositions(n - first, parts - 1):
            yield (first,) + rest


def multinomial_pmf(counts: tuple[int, ...], probs: np.ndarray) -> float:
    """P(counts) when len(counts) = n independent draws fall into categories with these probs."""
    out = float(factorial(sum(counts)))
    for c, q in zip(counts, probs):
        out *= q ** c / factorial(c)
    return out


def exact_vote_accuracy(probs: np.ndarray, n: int) -> float:
    """P(the plurality answer of n samples is the correct one), ties split evenly.

    If m answers share the top count and the correct answer is one of them, it
    wins with probability 1/m (a uniformly random tie-break).
    """
    total = 0.0
    for counts in compositions(n, len(probs)):
        top = max(counts)
        if counts[0] == top:
            total += multinomial_pmf(counts, probs) / sum(c == top for c in counts)
    return total


def simulate_vote_accuracy(probs: np.ndarray, n: int, trials: int, rng: np.random.Generator) -> float:
    """Monte Carlo estimate of the same quantity: draw n answers, vote, repeat."""
    counts = rng.multinomial(n, probs, size=trials)                     # (trials, K)
    jitter = rng.random(counts.shape) * 0.5                             # random tie-break, never changes a strict order
    winner = np.argmax(counts + jitter, axis=1)
    return float(np.mean(winner == 0))


def binary_majority_accuracy(p: float, n: int) -> float:
    """Closed form for two answers and odd n: P(Binomial(n, p) > n / 2)."""
    if n % 2 == 0:
        raise ValueError("n must be odd (even n can tie)")
    return sum(comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(n // 2 + 1, n + 1))


def pass_at_n(p: float, n: int) -> float:
    """P(at least one of n samples is correct): what a perfect verifier could reach."""
    return 1.0 - (1.0 - p) ** n


def best_of_n_accuracy(p: float, n: int, tpr: float, fpr: float) -> float:
    """Best-of-n with an imperfect verifier, computed exactly.

    The verifier accepts a correct answer with probability tpr and a wrong one
    with probability fpr. We pick uniformly among accepted samples, or, if none is
    accepted, uniformly among all samples. Returns P(the pick is correct).
    """
    cell = np.array([p * tpr, p * (1 - tpr), (1 - p) * fpr, (1 - p) * (1 - fpr)])
    total = 0.0
    for a, c, b, d in compositions(n, 4):          # accepted-correct, rejected-correct, accepted-wrong, rejected-wrong
        pr = multinomial_pmf((a, c, b, d), cell)
        total += pr * (a / (a + b) if a + b > 0 else c / n)
    return total
