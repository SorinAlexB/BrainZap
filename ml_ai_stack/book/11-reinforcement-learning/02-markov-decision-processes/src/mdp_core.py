"""Finite Markov decision processes from chapter 11.2.

A finite MDP is stored as arrays:
    P[s, a, s2]  probability of moving to s2 after action a in state s
    R[s, a]      expected immediate reward for action a in state s
A policy is an array pi[s, a] whose rows sum to 1.
Terminal states are absorbing (P[t, a, t] = 1) and pay 0.
"""
from __future__ import annotations

import numpy as np


class TabularMDP:
    def __init__(self, P, R, gamma: float, terminal=None):
        self.P = np.asarray(P, dtype=float)
        self.R = np.asarray(R, dtype=float)
        self.gamma = float(gamma)
        self.n_states, self.n_actions = self.R.shape
        if self.P.shape != (self.n_states, self.n_actions, self.n_states):
            raise ValueError("P must have shape (S, A, S) matching R's (S, A)")
        if not np.allclose(self.P.sum(axis=2), 1.0):
            raise ValueError("each P[s, a, :] must sum to 1")
        if not 0 <= self.gamma <= 1:
            raise ValueError("gamma must be in [0, 1]")
        self.terminal = np.zeros(self.n_states, bool) if terminal is None else np.asarray(terminal, bool)

    def policy_matrices(self, pi):
        """P_pi[s, s2] = sum_a pi(a|s) P[s, a, s2] and r_pi[s] = sum_a pi(a|s) R[s, a]."""
        pi = np.asarray(pi, dtype=float)
        return np.einsum("sa,sat->st", pi, self.P), (pi * self.R).sum(axis=1)

    def evaluate_exact(self, pi) -> np.ndarray:
        """Solve the Bellman expectation equation v = r_pi + gamma P_pi v as a linear system.

        Terminal states have value 0 and are removed from the system, which keeps
        it solvable for gamma = 1 when every policy reaches a terminal state.
        """
        P_pi, r_pi = self.policy_matrices(pi)
        live = ~self.terminal
        A = np.eye(live.sum()) - self.gamma * P_pi[np.ix_(live, live)]
        v = np.zeros(self.n_states)
        v[live] = np.linalg.solve(A, r_pi[live])
        return v

    def q_from_v(self, v) -> np.ndarray:
        """q(s, a) = R(s, a) + gamma * sum_s2 P(s2 | s, a) v(s2)."""
        return self.R + self.gamma * self.P @ np.asarray(v, dtype=float)

    def step(self, s: int, a: int, rng) -> tuple[int, float]:
        """Sample one transition. Rewards are deterministic given (s, a) in this module."""
        s2 = int(rng.choice(self.n_states, p=self.P[s, a]))
        return s2, float(self.R[s, a])


def uniform_policy(n_states: int, n_actions: int) -> np.ndarray:
    return np.full((n_states, n_actions), 1.0 / n_actions)


def gridworld(n: int = 4, gamma: float = 1.0) -> TabularMDP:
    """An n x n grid with terminal corners 0 and n*n - 1 and reward -1 per move.

    n = 4, gamma = 1 is Sutton and Barto's Example 4.1. Actions 0..3 = up, right,
    down, left. A move off the grid leaves the state unchanged.
    """
    moves = [(-1, 0), (0, 1), (1, 0), (0, -1)]
    S, A = n * n, 4
    P = np.zeros((S, A, S))
    R = np.zeros((S, A))
    terminal = np.zeros(S, bool)
    terminal[[0, S - 1]] = True
    for s in range(S):
        r, c = divmod(s, n)
        for a, (dr, dc) in enumerate(moves):
            if terminal[s]:
                P[s, a, s] = 1.0
                continue
            r2, c2 = r + dr, c + dc
            s2 = r2 * n + c2 if 0 <= r2 < n and 0 <= c2 < n else s
            P[s, a, s2] = 1.0
            R[s, a] = -1.0
    return TabularMDP(P, R, gamma=gamma, terminal=terminal)


def discounted_return(rewards, gamma: float) -> float:
    """G_0 = r_1 + gamma r_2 + gamma^2 r_3 + ..., computed backwards with G_t = r_{t+1} + gamma G_{t+1}."""
    g = 0.0
    for r in reversed(list(rewards)):
        g = r + gamma * g
    return g


def mc_value_estimate(mdp: TabularMDP, pi, s0: int, episodes: int, seed: int = 0,
                      max_steps: int = 10_000) -> tuple[float, float]:
    """Average discounted return from s0 over sampled episodes. Returns (mean, standard error)."""
    rng = np.random.default_rng(seed)
    pi = np.asarray(pi, dtype=float)
    returns = np.empty(episodes)
    for e in range(episodes):
        s, g, disc = s0, 0.0, 1.0
        for _ in range(max_steps):
            if mdp.terminal[s]:
                break
            a = int(rng.choice(mdp.n_actions, p=pi[s]))
            s, r = mdp.step(s, a, rng)
            g += disc * r
            disc *= mdp.gamma
        returns[e] = g
    return float(returns.mean()), float(returns.std(ddof=1) / np.sqrt(episodes))
