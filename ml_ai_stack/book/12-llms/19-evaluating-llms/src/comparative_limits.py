"""Limits of comparative evaluation (chapter 12.19, Step 11): pairs needed, adaptive pairing,
intransitive preferences, and win rates against a weak baseline."""
from __future__ import annotations

from math import erf, sqrt

import numpy as np


def pairs_needed(n: int) -> int:
    """Every model against every other once: n (n - 1) / 2."""
    return n * (n - 1) // 2


def bt_mm(wins: np.ndarray, iters: int = 60, prior: float = 0.5) -> np.ndarray:
    """Bradley-Terry scores (log scale, mean 0) from a wins matrix by the MM algorithm.
    wins[i, j] = number of times i beat j. `prior` adds a pseudo-win in each direction so scores stay finite."""
    n = wins.shape[0]
    w = wins + prior * (1 - np.eye(n))
    games = w + w.T
    p = np.ones(n)
    for _ in range(iters):
        denom = (games / (p[:, None] + p[None, :])).sum(1)
        p = w.sum(1) / denom
        p /= np.exp(np.log(p).mean())
    return np.log(p)


def kendall(a: np.ndarray, b: np.ndarray) -> float:
    iu = np.triu_indices(len(a), 1)
    return float((np.sign(a[:, None] - a[None, :]) * np.sign(b[:, None] - b[None, :]))[iu].mean())


def choose_pair(strategy: str, scores: np.ndarray, rng: np.random.Generator, n_close: int = 3) -> tuple[int, int]:
    """'random': uniform pair. 'close': one of the n_close pairs with the smallest current score gap."""
    n = len(scores)
    if strategy == "random":
        i, j = rng.choice(n, size=2, replace=False)
        return int(i), int(j)
    pairs = [(abs(scores[i] - scores[j]), i, j) for i in range(n) for j in range(i + 1, n)]
    pairs.sort()
    _, i, j = pairs[int(rng.integers(0, min(n_close, len(pairs))))]
    return i, j


def ranking_quality(skills: np.ndarray, strategy: str, budget: int, seed: int, batch: int = 10) -> float:
    """Kendall tau between the true skills and the Bradley-Terry fit after `budget` comparisons,
    where the 'close' strategy refits every `batch` comparisons and then pairs close-rated models."""
    rng = np.random.default_rng(seed)
    n = len(skills)
    wins = np.zeros((n, n))
    scores = np.zeros(n)
    for t in range(budget):
        if t % batch == 0:
            scores = bt_mm(wins)
        i, j = choose_pair("random" if t < 3 * pairs_needed(n) // 2 else strategy, scores, rng)
        if rng.random() < 1.0 / (1.0 + np.exp(-(skills[i] - skills[j]))):
            wins[i, j] += 1
        else:
            wins[j, i] += 1
    return kendall(bt_mm(wins), skills)


def cycle_win_matrix(p: float = 0.8, n_per_pair: int = 200, seed: int = 0) -> np.ndarray:
    """Rock-paper-scissors models: A beats B, B beats C, C beats A, each with probability p."""
    rng = np.random.default_rng(seed)
    wins = np.zeros((3, 3))
    for i, j in [(0, 1), (1, 2), (2, 0)]:
        k = rng.binomial(n_per_pair, p)
        wins[i, j], wins[j, i] = k, n_per_pair - k
    return wins


def bt_win_prob(scores: np.ndarray, i: int, j: int) -> float:
    return float(1 / (1 + np.exp(scores[j] - scores[i])))


def _phi(x: float) -> float:
    return 0.5 * (1 + erf(x / sqrt(2)))


def win_rate_vs_baseline(mu: float, mu_base: float) -> float:
    """Each answer's quality is N(mu, 1). P(model's answer beats the baseline's) = Phi((mu - mu_base) / sqrt 2)."""
    return _phi((mu - mu_base) / sqrt(2))


def acceptance_rate(mu: float, bar: float) -> float:
    """P(answer quality >= bar): the share of answers that meet an absolute quality bar."""
    return 1 - _phi(bar - mu)
