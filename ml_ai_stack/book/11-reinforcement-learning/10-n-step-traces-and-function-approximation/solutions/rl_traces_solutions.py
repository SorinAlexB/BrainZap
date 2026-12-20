"""Reference solutions for the chapter 11.10 exercises."""
from __future__ import annotations

import numpy as np

from rl_traces import random_walk_episode, true_values_walk


def lambda_weights(lam: float, T: int) -> np.ndarray:
    """Weights of the n-step returns n = 1..T-1 and of the full return in the lambda-return; they sum to 1."""
    w = np.array([(1 - lam) * lam ** (n - 1) for n in range(1, T)])
    return np.r_[w, lam ** (T - 1)]


def dutch_td_lambda(lam: float, alpha: float, episodes: int = 10, seed: int = 0, n_states: int = 19) -> float:
    """True online TD(lambda) for the tabular case (dutch traces, van Seijen and Sutton 2014). Returns the
    RMS error averaged over episodes."""
    rng = np.random.default_rng(seed)
    V = np.zeros(n_states + 2)
    true = true_values_walk(n_states)
    errs = []
    for _ in range(episodes):
        states, rewards = random_walk_episode(rng, n_states)
        z = np.zeros_like(V)
        v_old = 0.0
        for t in range(len(rewards)):
            s = states[t]
            x = np.zeros_like(V)
            x[s] = 1.0
            v = V[s]
            v_next = V[states[t + 1]] if t + 1 < len(rewards) else 0.0
            delta = rewards[t] + v_next - v
            z = lam * z + (1 - alpha * lam * z @ x) * x
            V += alpha * (delta + v - v_old) * z - alpha * (v - v_old) * x
            v_old = v_next
        errs.append(np.sqrt(np.mean((V[1:-1] - true[1:-1]) ** 2)))
    return float(np.mean(errs))


def polynomial_features(s: int, n: int = 1000, order: int = 5) -> np.ndarray:
    """Polynomial basis 1, u, u^2, ... on u = s / n."""
    u = s / n
    return np.array([u ** i for i in range(order + 1)])


def fourier_features(s: int, n: int = 1000, order: int = 5) -> np.ndarray:
    """Fourier cosine basis cos(i pi u) on u = s / n."""
    u = s / n
    return np.cos(np.pi * np.arange(order + 1) * u)


def lstd(feature_fn, episodes, gamma: float = 1.0, eps: float = 1e-3) -> np.ndarray:
    """Least-squares TD: solve A w = b with A = sum x (x - gamma x')^T and b = sum r x over observed
    transitions; the TD fixed point without a step size. episodes: list of (states, final reward)."""
    d = len(feature_fn(1))
    A = eps * np.eye(d)
    b = np.zeros(d)
    for states, G in episodes:
        for i, s in enumerate(states):
            x = feature_fn(s)
            if i + 1 < len(states):
                x2, r = feature_fn(states[i + 1]), 0.0
            else:
                x2, r = np.zeros(d), G
            A += np.outer(x, x - gamma * x2)
            b += r * x
    return np.linalg.solve(A, b)
