"""Multi-armed bandits from chapter 11.1: a Bernoulli bandit and three agents.

Every agent has the same two methods:
    select() -> int            choose an arm
    update(arm, reward)        learn from the reward just received
"""
from __future__ import annotations

import math

import numpy as np


class BernoulliBandit:
    """k arms; pulling arm a pays 1 with probability probs[a], else 0."""

    def __init__(self, probs, seed: int = 0):
        self.probs = np.asarray(probs, dtype=float)
        if self.probs.ndim != 1 or np.any((self.probs < 0) | (self.probs > 1)):
            raise ValueError("probs must be a 1-D array of probabilities")
        self.k = len(self.probs)
        self.rng = np.random.default_rng(seed)

    def pull(self, arm: int) -> float:
        return float(self.rng.random() < self.probs[arm])

    @property
    def best_mean(self) -> float:
        return float(self.probs.max())


class EpsilonGreedy:
    """With probability eps pick a random arm, otherwise the arm with the best sample mean."""

    def __init__(self, k: int, eps: float, seed: int = 0, initial: float = 0.0):
        self.k, self.eps = k, eps
        self.rng = np.random.default_rng(seed)
        self.counts = np.zeros(k, dtype=int)
        self.values = np.full(k, float(initial))

    def select(self) -> int:
        if self.rng.random() < self.eps:
            return int(self.rng.integers(self.k))
        best = np.flatnonzero(self.values == self.values.max())
        return int(self.rng.choice(best))          # break ties at random

    def update(self, arm: int, reward: float) -> None:
        self.counts[arm] += 1
        # incremental mean: Q_n = Q_{n-1} + (r - Q_{n-1}) / n
        self.values[arm] += (reward - self.values[arm]) / self.counts[arm]


class UCB1:
    """UCB1 of Auer, Cesa-Bianchi and Fischer (2002), for rewards in [0, 1].

    Play each arm once, then pick argmax  mean_a + c * sqrt(ln t / n_a)
    where t is the number of pulls so far. c = sqrt(2) is the original UCB1.
    """

    def __init__(self, k: int, c: float = math.sqrt(2)):
        self.k, self.c = k, c
        self.counts = np.zeros(k, dtype=int)
        self.values = np.zeros(k)
        self.t = 0

    def bonus(self) -> np.ndarray:
        return self.c * np.sqrt(math.log(self.t) / self.counts)

    def select(self) -> int:
        untried = np.flatnonzero(self.counts == 0)
        if len(untried):
            return int(untried[0])
        return int(np.argmax(self.values + self.bonus()))

    def update(self, arm: int, reward: float) -> None:
        self.t += 1
        self.counts[arm] += 1
        self.values[arm] += (reward - self.values[arm]) / self.counts[arm]


class ThompsonBernoulli:
    """Thompson sampling with a Beta(a0, b0) prior on each arm's success probability."""

    def __init__(self, k: int, seed: int = 0, a0: float = 1.0, b0: float = 1.0):
        self.k = k
        self.rng = np.random.default_rng(seed)
        self.alpha = np.full(k, float(a0))
        self.beta = np.full(k, float(b0))

    def select(self) -> int:
        samples = self.rng.beta(self.alpha, self.beta)   # one plausible mean per arm
        return int(np.argmax(samples))

    def update(self, arm: int, reward: float) -> None:
        self.alpha[arm] += reward          # successes
        self.beta[arm] += 1.0 - reward     # failures

    def posterior_mean(self) -> np.ndarray:
        return self.alpha / (self.alpha + self.beta)


def run(bandit: BernoulliBandit, agent, steps: int):
    """Play `steps` rounds. Return (arms chosen, rewards received) as arrays."""
    arms = np.empty(steps, dtype=int)
    rewards = np.empty(steps)
    for t in range(steps):
        a = agent.select()
        r = bandit.pull(a)
        agent.update(a, r)
        arms[t], rewards[t] = a, r
    return arms, rewards


def cumulative_regret(probs, arms) -> np.ndarray:
    """Pseudo-regret after each step: sum over t of (best mean - mean of arm played)."""
    probs = np.asarray(probs, dtype=float)
    return np.cumsum(probs.max() - probs[np.asarray(arms)])
