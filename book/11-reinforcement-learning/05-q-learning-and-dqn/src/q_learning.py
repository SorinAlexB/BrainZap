"""Tabular Q-learning and a tiny feature-based environment, chapter 11.5.

The cliff-walking environment and SARSA come from chapter 11.4 (module mc_td).
"""
from __future__ import annotations

import numpy as np


def epsilon_greedy(Q, s: int, eps: float, rng) -> int:
    if rng.random() < eps:
        return int(rng.integers(Q.shape[1]))
    best = np.flatnonzero(Q[s] == Q[s].max())
    return int(rng.choice(best))


def q_learning(env, episodes: int, alpha: float = 0.5, eps: float = 0.1, gamma: float = 1.0, seed: int = 0):
    """Off-policy TD control: target r + gamma max_a Q(s', a). Returns (Q, total reward per episode).

    env: reset() -> s, step(a) -> (s2, r, terminated), with n_states, n_actions attributes.
    """
    rng = np.random.default_rng(seed)
    Q = np.zeros((env.n_states, env.n_actions))
    totals = np.zeros(episodes)
    for ep in range(episodes):
        s = env.reset()
        while True:
            a = epsilon_greedy(Q, s, eps, rng)
            s2, r, done = env.step(a)
            totals[ep] += r
            target = r if done else r + gamma * Q[s2].max()
            Q[s, a] += alpha * (target - Q[s, a])
            if done:
                break
            s = s2
    return Q, totals


class Corridor:
    """n cells in a row; start in cell 0; action 1 moves right, 0 moves left (wall at cell 0).

    Reaching the last cell pays 1 and ends the episode; every other move pays 0.
    Observations are one-hot vectors, so a neural network can learn Q. With
    discount gamma, q*(s, right) = gamma ** (n - 2 - s) and q*(s, left) = gamma * v*(max(s - 1, 0)).
    """

    n_actions = 2

    def __init__(self, n: int = 6, max_steps: int = 50):
        self.n, self.max_steps = n, max_steps
        self.obs_dim = n
        self.s, self.t = 0, 0

    def _obs(self) -> np.ndarray:
        o = np.zeros(self.n, np.float32)
        o[self.s] = 1.0
        return o

    def reset(self, seed: int | None = None) -> np.ndarray:
        self.s, self.t = 0, 0
        return self._obs()

    def step(self, action: int):
        self.s = min(self.s + 1, self.n - 1) if action == 1 else max(self.s - 1, 0)
        self.t += 1
        terminated = self.s == self.n - 1
        truncated = self.t >= self.max_steps and not terminated
        return self._obs(), float(terminated), terminated, truncated

    def optimal_q(self, gamma: float) -> np.ndarray:
        """q*(s, a) for the non-terminal cells 0..n-2."""
        v = np.array([gamma ** (self.n - 2 - s) for s in range(self.n - 1)])
        q = np.zeros((self.n - 1, 2))
        q[:, 1] = v
        q[:, 0] = gamma * v[np.maximum(np.arange(self.n - 1) - 1, 0)]
        return q
