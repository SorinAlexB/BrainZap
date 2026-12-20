"""Reference solutions for the chapter 3.19 exercises."""
from __future__ import annotations

import numpy as np

from conditional_expectation import expected_wait_pattern


def expected_matches(n: int) -> float:
    """Expected number of fixed points of a random permutation of n items: n indicators of probability 1/n."""
    return 1.0


def penney_win_probability(a: str, b: str, n_sims: int = 20000, seed: int = 0) -> float:
    """Probability that pattern a appears before pattern b in fair coin tosses (by simulation)."""
    rng = np.random.default_rng(seed)
    k = max(len(a), len(b))
    wins = 0
    for _ in range(n_sims):
        s = ""
        while True:
            s = (s + ("H" if rng.random() < 0.5 else "T"))[-k:]
            if s.endswith(a):
                wins += 1
                break
            if s.endswith(b):
                break
    return wins / n_sims


def conway_odds(a: str, b: str) -> float:
    """Conway's leading-number algorithm: odds that b beats a are (L(a,a) - L(a,b)) : (L(b,b) - L(b,a)),
    where L(x, y) = sum of 2^(k-1) over k such that the last k letters of x equal the first k of y.
    Returns P(a before b)."""
    def L(x, y):
        return sum(2 ** (k - 1) for k in range(1, min(len(x), len(y)) + 1) if x[-k:] == y[:k])
    odds_b = (L(a, a) - L(a, b)) / (L(b, b) - L(b, a))
    return 1 / (1 + odds_b)


def expected_duration_fair(i: int, N: int) -> int:
    """Expected number of bets in a fair gambler's ruin from i to 0 or N: i (N - i)."""
    return i * (N - i)


def coupon_collector_var(n: int) -> float:
    """Variance of the coupon-collector time: sum over stages of (1 - p_k) / p_k^2 with p_k = (n - k + 1)/n."""
    return float(sum((1 - p) / p ** 2 for p in [(n - k) / n for k in range(n)]))


def wait_with_bias(pattern: str, p_heads: float) -> float:
    return expected_wait_pattern(pattern, p_heads)
