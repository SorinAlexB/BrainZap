"""Reference solutions for the chapter 11.1 exercises.

Exercise 1 (written). With constant eps, a random pull happens with probability
eps and picks each of the k arms with probability 1/k, so it costs the average
gap mean(Delta) in expectation. Once the greedy part has found the best arm,
regret grows by eps * mean(Delta) per step: a straight line, linear regret.
For PROBS = [0.3, 0.5, 0.55, 0.6, 0.7] and eps = 0.1 that is 0.1 * 0.17 = 0.017.

Exercise 5 (written). The Lai-Robbins bound is asymptotic: it says
liminf R_T / ln T >= C as T -> infinity. At a finite T, regret can lie below
C ln T, because the bound ignores lower-order terms and because arms with tiny
gaps have not yet been told apart (each costs little per pull anyway).
"""
from __future__ import annotations

import math

import numpy as np


def epsilon_greedy_slope(probs, eps: float) -> float:
    """Long-run regret per step of constant-eps epsilon-greedy that has found the best arm."""
    probs = np.asarray(probs, dtype=float)
    return float(eps * np.mean(probs.max() - probs))


def constant_step_estimate(rewards, alpha: float, q0: float = 0.0) -> float:
    """Q_{n} = Q_{n-1} + alpha (R_n - Q_{n-1}), starting from q0."""
    q = q0
    for r in rewards:
        q += alpha * (r - q)
    return q


def recency_weights(n: int, alpha: float) -> tuple[float, np.ndarray]:
    """Weights (w0, w) with Q_n = w0 * q0 + sum_i w[i] * R_{i+1}.

    w0 = (1 - alpha)^n and w[i] = alpha (1 - alpha)^(n - 1 - i): an exponential
    recency-weighted average. The weights sum to 1.
    """
    i = np.arange(n)
    return (1 - alpha) ** n, alpha * (1 - alpha) ** (n - 1 - i)


class OptimisticGreedy:
    """Pure greedy, but every arm starts with one imaginary reward of `initial`.

    With initial = 1 (the largest possible reward) every untried arm looks
    perfect, so greedy tries them all and keeps trying any arm whose estimate
    is still inflated. The imaginary reward's weight fades as 1 / (n + 1).
    """

    def __init__(self, k: int, initial: float = 1.0, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.counts = np.ones(k)
        self.values = np.full(k, float(initial))

    def select(self) -> int:
        best = np.flatnonzero(self.values == self.values.max())
        return int(self.rng.choice(best))

    def update(self, arm: int, reward: float) -> None:
        self.counts[arm] += 1
        self.values[arm] += (reward - self.values[arm]) / self.counts[arm]


class GradientBandit:
    """Softmax over preferences H, updated by H += alpha (R - baseline)(1[a = A] - pi)."""

    def __init__(self, k: int, alpha: float = 0.1, seed: int = 0, use_baseline: bool = True):
        self.rng = np.random.default_rng(seed)
        self.h = np.zeros(k)
        self.alpha = alpha
        self.use_baseline = use_baseline
        self.baseline, self.t = 0.0, 0

    def policy(self) -> np.ndarray:
        z = np.exp(self.h - self.h.max())
        return z / z.sum()

    def select(self) -> int:
        return int(self.rng.choice(len(self.h), p=self.policy()))

    def update(self, arm: int, reward: float) -> None:
        pi = self.policy()
        self.t += 1
        b = self.baseline if self.use_baseline else 0.0
        onehot = np.zeros_like(pi)
        onehot[arm] = 1.0
        self.h += self.alpha * (reward - b) * (onehot - pi)
        self.baseline += (reward - self.baseline) / self.t


def bernoulli_kl(p: float, q: float) -> float:
    """KL(Bernoulli(p) || Bernoulli(q)) in nats; 0 log 0 is taken as 0."""
    if not (0 <= p <= 1 and 0 < q < 1):
        raise ValueError("need 0 <= p <= 1 and 0 < q < 1")
    out = 0.0
    if p > 0:
        out += p * math.log(p / q)
    if p < 1:
        out += (1 - p) * math.log((1 - p) / (1 - q))
    return out


def lai_robbins_constant(probs) -> float:
    """C = sum over suboptimal arms of gap / KL(mu_a || mu_best)."""
    probs = np.asarray(probs, dtype=float)
    best = probs.max()
    return float(sum((best - p) / bernoulli_kl(p, best) for p in probs if p < best))
