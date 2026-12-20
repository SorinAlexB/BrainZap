"""Reference solutions for the chapter 3.20 exercises."""
from __future__ import annotations

import math

import numpy as np


def binomial_mgf(t: float, n: int, p: float) -> float:
    """Product of n Bernoulli MGFs."""
    return (1 - p + p * math.exp(t)) ** n


def max_uniform_mean(n: int) -> float:
    return n / (n + 1)


def expected_best_of_n_normal(n: int, sims: int = 200000, seed: int = 0) -> float:
    """Expected maximum of n standard normals by simulation (no closed form for general n)."""
    return float(np.random.default_rng(seed).normal(size=(sims // n + 1, n)).max(1).mean())


def gumbel_max_sample(logits: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    """Sample categories with probabilities softmax(logits) via argmax(logits + Gumbel noise)."""
    rng = np.random.default_rng(seed)
    g = -np.log(-np.log(rng.random((n, len(logits)))))
    return np.argmax(logits + g, axis=1)


def chi_square_from_normals(k: int, sims: int, seed: int = 0) -> np.ndarray:
    """Sum of k squared standard normals: chi-square(k) = Gamma(k/2, rate 1/2)."""
    return (np.random.default_rng(seed).normal(size=(sims, k)) ** 2).sum(1)
