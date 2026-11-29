"""Reference solutions for the chapter 7.1 exercises.

Exercise 1 (count). Each of the n variables appears as x_i, as not x_i, or not
at all: 3^n conjunctions. The all-zero hypothesis (for example x_1 and not x_1)
is one more, so |H| = 3^n + 1. For n = 10, eps = 0.1, delta = 0.01:
(ln 59050 + ln 100) / 0.1 = 155.9..., so m = 156.

Exercise 2 (invert). For |H| = 1001, m = 1000, delta = 0.05: realizable
eps = 0.0099, agnostic eps = 0.1456. Noise costs a factor of about 15 here.

Exercise 3 (inequality). f(u) = e^(-u) - (1 - u) has f(0) = 0 and
f'(u) = 1 - e^(-u) >= 0 for u >= 0, so 1 - u <= e^(-u) for all u >= 0. With
u = eps in [0, 1] both sides are non-negative, so raising to the power m keeps
the order: (1 - eps)^m <= e^(-eps m). Independence is used when the probability
that a fixed bad h is right on all m examples is written as the product of m
factors, each below 1 - eps. With dependent examples (say m copies of one
point) that product is wrong and the bound fails.

Exercise 5(a) (intervals). Let the target be [a, b] with mass p = D([a, b]).
The tightest fit is contained in [a, b], so its error is the mass of
[a, a') plus (b', b]. If p <= eps there is nothing to prove. Otherwise define
a_e = inf{s : D([a, s]) >= eps/2}. By continuity from the left,
D([a, a_e)) <= eps/2 <= D([a, a_e]); define b_e symmetrically. If some
sample falls in the closed region [a, a_e] (mass at least eps/2) then
a' <= a_e and the left error D([a, a')) <= D([a, a_e)) <= eps/2; likewise on
the right. So error > eps requires that one of the
two regions of mass at least eps/2 receives no sample, which has probability at most
2 (1 - eps/2)^m <= 2 exp(-eps m / 2). Setting this <= delta gives
m >= (2/eps) ln(2/delta).
"""
from __future__ import annotations

import math

import numpy as np


def conjunction_sample_size(n: int, eps: float, delta: float) -> int:
    """Theorem 1 sample size for conjunctions over n Boolean variables."""
    return math.ceil((math.log(3**n + 1) + math.log(1 / delta)) / eps)


def realizable_epsilon(h_size: int, m: int, delta: float) -> float:
    """eps = (ln|H| + ln(1/delta)) / m."""
    return (math.log(h_size) + math.log(1 / delta)) / m


def agnostic_epsilon(h_size: int, m: int, delta: float) -> float:
    """eps = sqrt(2 ln(2|H|/delta) / m)."""
    return math.sqrt(2 * math.log(2 * h_size / delta) / m)


def max_models(m: int, t: float, delta: float) -> int:
    """Largest k with 2 k exp(-2 m t^2) <= delta."""
    return math.floor(delta / 2 * math.exp(2 * m * t**2))


def tightest_interval(x: np.ndarray, y: np.ndarray) -> tuple[float, float] | None:
    """[min positive x, max positive x], or None (empty interval) if no positives."""
    pos = x[y == 1]
    if pos.size == 0:
        return None
    return float(pos.min()), float(pos.max())


def interval_error(learned: tuple[float, float] | None, target: tuple[float, float]) -> float:
    """Mass of the symmetric difference under x ~ U[0, 1]."""
    a, b = target
    if learned is None:
        return b - a
    c, d = learned
    overlap = max(0.0, min(b, d) - max(a, c))
    return (b - a) + (d - c) - 2 * overlap


def interval_failure_rate(m: int, eps: float, target: tuple[float, float],
                          trials: int, seed: int = 0) -> float:
    """Fraction of trials where the tightest fit has error > eps."""
    rng = np.random.default_rng(seed)
    a, b = target
    fails = 0
    for _ in range(trials):
        x = rng.random(m)
        y = ((x >= a) & (x <= b)).astype(int)
        fails += interval_error(tightest_interval(x, y), target) > eps
    return fails / trials
