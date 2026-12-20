"""Reference solutions for the chapter 3.22 exercises."""
from __future__ import annotations

import numpy as np

from markov_chains import absorbing, check_stochastic, stationary_solve


def bigram_chain(text: str) -> tuple[list[str], np.ndarray]:
    """Character bigram transition matrix: a Markov chain language model."""
    chars = sorted(set(text))
    idx = {c: i for i, c in enumerate(chars)}
    C = np.zeros((len(chars), len(chars)))
    for a, b in zip(text, text[1:]):
        C[idx[a], idx[b]] += 1
    C[C.sum(1) == 0] = 1  # a character seen only at the end: uniform next character
    return chars, C / C.sum(1, keepdims=True)


def mean_return_time(P: np.ndarray, state: int) -> float:
    """Kac's formula: expected return time to a state is 1 / pi(state)."""
    return float(1 / stationary_solve(P)[state])


def improve_funnel(F: np.ndarray, src: int, dst: int, leave: int, shift: float) -> float:
    """Move `shift` probability from src -> leave to src -> dst; return the new P(purchase) from state 0."""
    G = check_stochastic(F).copy()
    G[src, leave] -= shift
    G[src, dst] += shift
    _, B, _ = absorbing(G, [4, 5])
    return float(B[0, 0])


def thinned_poisson(rate_fn, rate_max: float, horizon: float, seed: int = 0) -> np.ndarray:
    """Non-homogeneous Poisson process by thinning (Lewis and Shedler)."""
    rng = np.random.default_rng(seed)
    n = rng.poisson(rate_max * horizon)
    t = np.sort(rng.uniform(0, horizon, n))
    keep = rng.random(n) < rate_fn(t) / rate_max
    return t[keep]
