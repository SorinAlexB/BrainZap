"""Monte Carlo and temporal-difference learning, chapter 11.4.

Environments follow the Gymnasium convention:
    reset() -> state
    step(action) -> (next_state, reward, terminated)
"""
from __future__ import annotations

import numpy as np


class RandomWalk:
    """Sutton and Barto's Example 6.2: states 1..5 (A..E) between two exits 0 and 6.

    Start in the middle (3). Each step moves left or right with probability 1/2
    (there is no choice: we only predict). Exiting right pays 1, everything else 0.
    True values with gamma = 1: v(s) = s / 6 for s = 1..5.
    """

    n_states = 7
    true_values = np.arange(1, 6) / 6

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.s = 3

    def reset(self) -> int:
        self.s = 3
        return self.s

    def step(self, action=None):
        self.s += 1 if self.rng.random() < 0.5 else -1
        terminated = self.s in (0, 6)
        reward = 1.0 if self.s == 6 else 0.0
        return self.s, reward, terminated


def generate_episode(env) -> list[tuple[int, float]]:
    """Play one episode. Returns [(S_0, R_1), (S_1, R_2), ...] (the state and the reward that followed)."""
    s = env.reset()
    out = []
    while True:
        s2, r, done = env.step()
        out.append((s, r))
        if done:
            return out
        s = s2


def mc_prediction(env, episodes: int, alpha: float | None = None, gamma: float = 1.0,
                  v0: float = 0.5, n_states: int = 7):
    """Every-visit Monte Carlo prediction.

    alpha=None averages all returns seen (sample mean); a number uses the
    constant-step update V(s) += alpha (G - V(s)). Terminal states stay at 0.
    Returns the history of V after each episode, shape (episodes + 1, n_states).
    """
    V = np.full(n_states, float(v0))
    V[[0, n_states - 1]] = 0.0
    counts = np.zeros(n_states)
    history = [V.copy()]
    for _ in range(episodes):
        g = 0.0
        for s, r in reversed(generate_episode(env)):
            g = r + gamma * g
            counts[s] += 1
            step = 1.0 / counts[s] if alpha is None else alpha
            V[s] += step * (g - V[s])
        history.append(V.copy())
    return np.array(history)


def td0_prediction(env, episodes: int, alpha: float, gamma: float = 1.0, v0: float = 0.5, n_states: int = 7):
    """TD(0): after every step, V(S) += alpha (R + gamma V(S') - V(S)). Same return shape as mc_prediction."""
    V = np.full(n_states, float(v0))
    V[[0, n_states - 1]] = 0.0
    history = [V.copy()]
    for _ in range(episodes):
        s = env.reset()
        while True:
            s2, r, done = env.step()
            target = r + (0.0 if done else gamma * V[s2])
            V[s] += alpha * (target - V[s])
            s = s2
            if done:
                break
        history.append(V.copy())
    return np.array(history)


def rms_error(history, true_values=RandomWalk.true_values) -> np.ndarray:
    """Root-mean-square error over the five non-terminal states, after each episode."""
    return np.sqrt(((np.asarray(history)[:, 1:6] - true_values) ** 2).mean(axis=1))


class CliffWalking:
    """Sutton and Barto's Example 6.6: a 4 x 12 grid with a cliff along the bottom edge.

    Start at the bottom-left, goal at the bottom-right. Every move costs -1;
    stepping into a cliff cell costs -100 and sends the agent back to the start
    (the episode continues). Actions: 0 up, 1 right, 2 down, 3 left.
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
    """Random action with probability eps, else a greedy action (ties broken at random)."""
    if rng.random() < eps:
        return int(rng.integers(Q.shape[1]))
    best = np.flatnonzero(Q[s] == Q[s].max())
    return int(rng.choice(best))


def sarsa(env, episodes: int, alpha: float = 0.5, eps: float = 0.1, gamma: float = 1.0, seed: int = 0):
    """On-policy TD control. Returns (Q, total reward of each episode)."""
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
    """States visited by the greedy policy from the start (stops at the goal or after max_steps)."""
    s = env.reset()
    path = [s]
    for _ in range(max_steps):
        s, _, done = env.step(int(np.argmax(Q[s])))
        path.append(s)
        if done:
            break
    return path


def render_path(env, path) -> list[str]:
    """Grid rows with S start, G goal, C cliff, * cells on the path, . elsewhere."""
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
