"""Conditional expectation and first-step analysis: E[Y | X] as the best predictor, Adam's law and Eve's
law checked by simulation, random sums (Wald's identity), gambler's ruin probabilities and durations by
solving linear equations, expected waiting times for coin patterns, and indicator-variable arguments
(coupon collector, matches, distinct values). Chapter 3.19."""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- E[Y | X] as a predictor
def conditional_mean_by_group(x: np.ndarray, y: np.ndarray) -> dict:
    """Estimate E[Y | X = x] for a discrete X by the average of Y in each group."""
    return {v: float(y[x == v].mean()) for v in np.unique(x)}


def mse(pred: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((pred - y) ** 2))


def two_dice(n: int, seed: int = 0):
    """X = first die, Y = sum of two dice."""
    rng = np.random.default_rng(seed)
    a, b = rng.integers(1, 7, n), rng.integers(1, 7, n)
    return a, a + b


# ---------------------------------------------------------------- random sums
def random_sum(n_sims: int, lam: float, mean_x: float, sd_x: float, seed: int = 0) -> np.ndarray:
    """S = X_1 + ... + X_N with N ~ Poisson(lam) and X_i ~ Normal(mean_x, sd_x), independent."""
    rng = np.random.default_rng(seed)
    N = rng.poisson(lam, n_sims)
    total = rng.normal(mean_x * N, sd_x * np.sqrt(N))
    return total


def random_sum_moments(lam: float, mean_x: float, sd_x: float) -> tuple[float, float]:
    """Adam's law: E[S] = E[N] E[X]. Eve's law: Var(S) = E[N] Var(X) + Var(N) E[X]^2."""
    return lam * mean_x, lam * sd_x ** 2 + lam * mean_x ** 2


# ---------------------------------------------------------------- gambler's ruin
def ruin_probability(i: int, N: int, p: float) -> float:
    """Probability that a gambler starting with i reaches N before 0, winning each bet with probability p."""
    if p == 0.5:
        return i / N
    r = (1 - p) / p
    return (1 - r ** i) / (1 - r ** N)


def first_step_solve(N: int, p: float) -> tuple[np.ndarray, np.ndarray]:
    """Solve the first-step equations for every start 0..N: win probability w_i = p w_{i+1} + q w_{i-1} with
    w_0 = 0, w_N = 1, and expected duration d_i = 1 + p d_{i+1} + q d_{i-1} with d_0 = d_N = 0."""
    A = np.zeros((N + 1, N + 1))
    bw, bd = np.zeros(N + 1), np.zeros(N + 1)
    for i in range(N + 1):
        A[i, i] = 1
        if 0 < i < N:
            A[i, i + 1] = -p
            A[i, i - 1] = -(1 - p)
            bd[i] = 1
    bw[N] = 1
    return np.linalg.solve(A, bw), np.linalg.solve(A, bd)


def simulate_ruin(i: int, N: int, p: float, n_sims: int = 20000, seed: int = 0) -> tuple[float, float]:
    """Monte Carlo estimate of the win probability and the expected number of bets."""
    rng = np.random.default_rng(seed)
    wins, steps = 0, 0
    for _ in range(n_sims):
        x, t = i, 0
        while 0 < x < N:
            x += 1 if rng.random() < p else -1
            t += 1
        wins += x == N
        steps += t
    return wins / n_sims, steps / n_sims


# ---------------------------------------------------------------- waiting for patterns
def expected_wait_pattern(pattern: str, p_heads: float = 0.5) -> float:
    """Expected number of tosses until `pattern` (a string of H and T) first appears, by first-step analysis
    on the states 'length of the longest prefix of the pattern matched so far' (a KMP automaton)."""
    k = len(pattern)
    prob = {"H": p_heads, "T": 1 - p_heads}

    def next_state(state: int, c: str) -> int:
        s = pattern[:state] + c
        for L in range(min(len(s), k), -1, -1):
            if s.endswith(pattern[:L]):
                return L
        return 0

    A = np.eye(k)
    b = np.ones(k)
    for s in range(k):
        for c in "HT":
            n = next_state(s, c)
            if n < k:
                A[s, n] -= prob[c]
    return float(np.linalg.solve(A, b)[0])


def simulate_wait(pattern: str, n_sims: int = 20000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    total = 0
    k = len(pattern)
    for _ in range(n_sims):
        s = ""
        while not s.endswith(pattern):
            s = (s + ("H" if rng.random() < 0.5 else "T"))[-k:]
            total += 1
    return total / n_sims


# ---------------------------------------------------------------- indicator variables
def coupon_collector_mean(n: int) -> float:
    """Expected draws to see all n coupons: n (1 + 1/2 + ... + 1/n), by splitting the wait into stages."""
    return n * sum(1 / k for k in range(1, n + 1))


def expected_distinct(n_values: int, draws: int) -> float:
    """Expected number of distinct values among `draws` uniform draws from n_values: by indicators,
    n (1 - (1 - 1/n)^draws)."""
    return n_values * (1 - (1 - 1 / n_values) ** draws)


def simulate_distinct(n_values: int, draws: int, n_sims: int = 5000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    return float(np.mean([len(np.unique(rng.integers(0, n_values, draws))) for _ in range(n_sims)]))
