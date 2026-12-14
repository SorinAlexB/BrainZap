"""Reference solutions for the chapter 11.2 exercises.

Exercise 3 (written). Under "always up", cells 1, 2, 3 bump into the top wall
forever and never reach an exit. Their rows of I - Q are all zero when
gamma = 1 (I - 1 = 0 on the diagonal, nothing else), so the matrix is singular:
an infinite sum of -1 rewards has no finite value. With gamma = 0.9 each such
cell is worth -1 - 0.9 - 0.81 - ... = -1 / (1 - 0.9) = -10, and so is every
cell whose path leads into them; cells 4, 8, 12 walk up into the exit at 0 and
are worth -1, -1.9 and -2.71.

Exercise 5 (written). For two value vectors u and w,
    (T u - T w)(s) = gamma * sum_s2 P_pi(s, s2) (u(s2) - w(s2)).
Each row of P_pi is a probability distribution, so the weighted average of
(u - w) is at most max |u - w| in absolute value. Hence
    ||T u - T w||_inf <= gamma ||u - w||_inf,
T is a gamma-contraction, and by Banach's fixed-point theorem it has exactly one
fixed point v_pi, which repeated application of T reaches from any start.
"""
from __future__ import annotations

import numpy as np

from mdp_core import TabularMDP, gridworld


def all_returns(rewards, gamma: float) -> np.ndarray:
    """G_t for every t, with G_t = r_{t+1} + gamma G_{t+1} computed backwards."""
    rewards = np.asarray(rewards, dtype=float)
    out = np.zeros(len(rewards))
    g = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        g = rewards[t] + gamma * g
        out[t] = g
    return out


def two_state_values(gamma: float) -> tuple[float, float]:
    """Closed form for the Step 1 example: v0 = 2 / (1 - 0.5 gamma - 0.5 gamma^2), v1 = gamma v0."""
    v0 = 2.0 / (1.0 - 0.5 * gamma - 0.5 * gamma**2)
    return v0, gamma * v0


def always_up_values(gamma: float) -> np.ndarray:
    """Exact values on the 4x4 grid of the deterministic policy 'always move up'."""
    mdp = gridworld(4, gamma=gamma)
    pi = np.zeros((16, 4))
    pi[:, 0] = 1.0
    return mdp.evaluate_exact(pi)


def successor_matrix(P_pi, gamma: float) -> np.ndarray:
    """M = (I - gamma P_pi)^-1: M[s, s2] is the expected discounted number of visits to s2 from s."""
    P_pi = np.asarray(P_pi, dtype=float)
    return np.linalg.inv(np.eye(len(P_pi)) - gamma * P_pi)


def mc_discounted_visits(P_pi, s0: int, gamma: float, episodes: int, horizon: int, seed: int = 0) -> np.ndarray:
    """Monte Carlo estimate of row s0 of the successor matrix (truncated at `horizon` steps)."""
    rng = np.random.default_rng(seed)
    P_pi = np.asarray(P_pi, dtype=float)
    n = len(P_pi)
    counts = np.zeros(n)
    for _ in range(episodes):
        s, disc = s0, 1.0
        for _ in range(horizon):
            counts[s] += disc
            disc *= gamma
            s = int(rng.choice(n, p=P_pi[s]))
    return counts / episodes


def bellman_contraction_ratio(mdp: TabularMDP, pi, u, w) -> float:
    """||T u - T w||_inf / ||u - w||_inf for the Bellman expectation operator T of policy pi."""
    P_pi, r_pi = mdp.policy_matrices(pi)
    Tu = r_pi + mdp.gamma * P_pi @ u
    Tw = r_pi + mdp.gamma * P_pi @ w
    return float(np.abs(Tu - Tw).max() / np.abs(np.asarray(u) - np.asarray(w)).max())
