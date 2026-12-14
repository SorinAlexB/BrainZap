"""Tabular Q-learning, SARSA, cliff walking and a tiny one-hot corridor, chapter 11.5.

CliffWalking and SARSA are repeated from chapter 11.4 so that this chapter stands alone.
"""
from __future__ import annotations

import numpy as np


class CliffWalking:
    """Sutton and Barto's Example 6.6: 4 x 12 grid, cliff along the bottom edge.

    Every move costs -1; stepping into the cliff costs -100 and returns the agent to the
    start (the episode continues). Actions: 0 up, 1 right, 2 down, 3 left.
    """

    rows, cols = 4, 12
    n_states, n_actions = rows * cols, 4
    start, goal = (rows - 1) * cols, rows * cols - 1
    moves = [(-1, 0), (0, 1), (1, 0), (0, -1)]

    def __init__(self):
        self.s = self.start

    def is_cliff(self, s: int) -> bool:
        r, c = divmod(s, self.cols)
        return r == self.rows - 1 and 0 < c < self.cols - 1

    def reset(self) -> int:
        self.s = self.start
        return self.s

    def step(self, action: int):
        r, c = divmod(self.s, self.cols)
        dr, dc = self.moves[action]
        r, c = min(max(r + dr, 0), self.rows - 1), min(max(c + dc, 0), self.cols - 1)
        s2 = r * self.cols + c
        if self.is_cliff(s2):
            self.s = self.start
            return self.s, -100.0, False
        self.s = s2
        return s2, -1.0, s2 == self.goal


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


def sarsa(env, episodes: int, alpha: float = 0.5, eps: float = 0.1, gamma: float = 1.0, seed: int = 0):
    """On-policy TD control (chapter 11.4), for comparison. Returns (Q, total reward per episode)."""
    rng = np.random.default_rng(seed)
    Q = np.zeros((env.n_states, env.n_actions))
    totals = np.zeros(episodes)
    for ep in range(episodes):
        s = env.reset()
        a = epsilon_greedy(Q, s, eps, rng)
        while True:
            s2, r, done = env.step(a)
            totals[ep] += r
            if done:
                Q[s, a] += alpha * (r - Q[s, a])
                break
            a2 = epsilon_greedy(Q, s2, eps, rng)
            Q[s, a] += alpha * (r + gamma * Q[s2, a2] - Q[s, a])
            s, a = s2, a2
    return Q, totals


def greedy_path(env, Q, max_steps: int = 100) -> list[int]:
    """States visited by the greedy policy from the start."""
    s = env.reset()
    path = [s]
    for _ in range(max_steps):
        s, _, done = env.step(int(np.argmax(Q[s])))
        path.append(s)
        if done:
            break
    return path


def render_path(env, path) -> list[str]:
    """Grid rows: S start, G goal, C cliff, * on the path, . elsewhere."""
    on_path = set(path)
    rows = []
    for r in range(env.rows):
        line = ""
        for c in range(env.cols):
            s = r * env.cols + c
            line += ("S" if s == env.start else "G" if s == env.goal else "C" if env.is_cliff(s)
                     else "*" if s in on_path else ".")
        rows.append(line)
    return rows


def optimal_q_by_value_iteration(env, gamma: float = 1.0, sweeps: int = 300) -> np.ndarray:
    """Exact q* of a deterministic tabular env, from its model (found by querying step)."""
    n_s, n_a = env.n_states, env.n_actions
    nxt, rew = np.zeros((n_s, n_a), int), np.zeros((n_s, n_a))
    for s in range(n_s):
        for a in range(n_a):
            env.s = s
            nxt[s, a], rew[s, a], _ = env.step(a)
    q = np.zeros((n_s, n_a))
    for _ in range(sweeps):
        v = q.max(axis=1)
        v[env.goal] = 0.0
        q = rew + gamma * np.where(nxt == env.goal, 0.0, v[nxt])
        q[env.goal] = 0.0
    return q
