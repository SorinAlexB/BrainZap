"""Dynamic programming for finite MDPs, chapter 11.3.

MDPs are given as arrays, as in chapter 11.2:
    P[s, a, s2] transition probabilities, R[s, a] expected rewards,
    gamma discount, terminal boolean mask (terminal states are absorbing, reward 0).
"""
from __future__ import annotations

import numpy as np

UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]

FROZEN_LAKE_4X4 = ["SFFF",
                   "FHFH",
                   "FFFH",
                   "HFFG"]


class FiniteMDP:
    def __init__(self, P, R, gamma: float, terminal=None):
        self.P = np.asarray(P, dtype=float)
        self.R = np.asarray(R, dtype=float)
        self.gamma = float(gamma)
        self.n_states, self.n_actions = self.R.shape
        self.terminal = np.zeros(self.n_states, bool) if terminal is None else np.asarray(terminal, bool)

    def q_from_v(self, v) -> np.ndarray:
        return self.R + self.gamma * self.P @ v

    def evaluate_exact(self, pi) -> np.ndarray:
        """v_pi from the linear system (I - gamma P_pi) v = r_pi, terminal states fixed at 0."""
        P_pi = np.einsum("sa,sat->st", pi, self.P)
        r_pi = (pi * self.R).sum(axis=1)
        live = ~self.terminal
        v = np.zeros(self.n_states)
        v[live] = np.linalg.solve(np.eye(live.sum()) - self.gamma * P_pi[np.ix_(live, live)], r_pi[live])
        return v


def gridworld(n: int = 4) -> FiniteMDP:
    """Sutton and Barto's Example 4.1 for n = 4: exits at the two corners, -1 per move, gamma = 1."""
    S = n * n
    P, R = np.zeros((S, 4, S)), np.zeros((S, 4))
    terminal = np.zeros(S, bool)
    terminal[[0, S - 1]] = True
    for s in range(S):
        r, c = divmod(s, n)
        for a, (dr, dc) in enumerate(MOVES):
            if terminal[s]:
                P[s, a, s] = 1.0
                continue
            r2, c2 = r + dr, c + dc
            P[s, a, r2 * n + c2 if 0 <= r2 < n and 0 <= c2 < n else s] = 1.0
            R[s, a] = -1.0
    return FiniteMDP(P, R, 1.0, terminal)


def frozen_lake(desc=FROZEN_LAKE_4X4, slippery: bool = True, gamma: float = 0.99) -> FiniteMDP:
    """A FrozenLake-like grid: S start, F frozen, H hole (terminal, reward 0), G goal (terminal, reward 1).

    On slippery ice the agent moves in the intended direction with probability 1/3
    and in each of the two perpendicular directions with probability 1/3. Moving
    into the edge leaves it in place. The reward 1 is paid on the move that enters G.
    """
    rows, cols = len(desc), len(desc[0])
    S = rows * cols
    flat = "".join(desc)
    terminal = np.array([ch in "HG" for ch in flat])
    P, R = np.zeros((S, 4, S)), np.zeros((S, 4))
    for s in range(S):
        r, c = divmod(s, cols)
        for a in range(4):
            if terminal[s]:
                P[s, a, s] = 1.0
                continue
            outcomes = [(a - 1) % 4, a, (a + 1) % 4] if slippery else [a]
            for b in outcomes:
                dr, dc = MOVES[b]
                r2, c2 = min(max(r + dr, 0), rows - 1), min(max(c + dc, 0), cols - 1)
                s2 = r2 * cols + c2
                p = 1.0 / len(outcomes)
                P[s, a, s2] += p
                R[s, a] += p * (flat[s2] == "G")
    return FiniteMDP(P, R, gamma, terminal)


def policy_evaluation(mdp: FiniteMDP, pi, theta: float = 1e-10, max_sweeps: int = 100_000, in_place: bool = False):
    """Iterate v <- r_pi + gamma P_pi v until the largest change is below theta. Returns (v, sweeps).

    in_place=True updates states one at a time and uses new values immediately (Gauss-Seidel).
    """
    pi = np.asarray(pi, dtype=float)
    P_pi = np.einsum("sa,sat->st", pi, mdp.P)
    r_pi = (pi * mdp.R).sum(axis=1)
    v = np.zeros(mdp.n_states)
    for sweep in range(1, max_sweeps + 1):
        if in_place:
            delta = 0.0
            for s in range(mdp.n_states):
                new = r_pi[s] + mdp.gamma * P_pi[s] @ v
                delta = max(delta, abs(new - v[s]))
                v[s] = new
        else:
            new = r_pi + mdp.gamma * P_pi @ v
            delta = np.abs(new - v).max()
            v = new
        if delta < theta:
            return v, sweep
    raise RuntimeError("policy evaluation did not converge")


def greedy_policy(mdp: FiniteMDP, v, old_pi=None, tol: float = 1e-9) -> np.ndarray:
    """Deterministic policy taking argmax_a q(s, a). Keeps the old action when it is tied for best."""
    q = mdp.q_from_v(v)
    best = q.argmax(axis=1)
    if old_pi is not None:
        old = np.asarray(old_pi).argmax(axis=1)
        keep = q[np.arange(mdp.n_states), old] >= q.max(axis=1) - tol
        best = np.where(keep, old, best)
    pi = np.zeros((mdp.n_states, mdp.n_actions))
    pi[np.arange(mdp.n_states), best] = 1.0
    return pi


def policy_iteration(mdp: FiniteMDP, theta: float = 1e-10):
    """Alternate full evaluation and greedy improvement until the policy is stable.

    Returns (pi, v, number of evaluations). Starts from the uniform random policy.
    With gamma = 1 every policy visited must reach a terminal state, or its
    evaluation does not converge.
    """
    pi = np.full((mdp.n_states, mdp.n_actions), 1.0 / mdp.n_actions)
    for it in range(1, 10_000):
        v, _ = policy_evaluation(mdp, pi, theta)
        new_pi = greedy_policy(mdp, v, old_pi=pi if it > 1 else None)
        if it > 1 and np.array_equal(new_pi, pi):
            return pi, v, it
        pi = new_pi
    raise RuntimeError("policy iteration did not converge")


def value_iteration(mdp: FiniteMDP, theta: float = 1e-10, max_sweeps: int = 100_000):
    """Iterate v <- max_a [R + gamma P v] until the largest change is below theta. Returns (v, pi, sweeps)."""
    v = np.zeros(mdp.n_states)
    for sweep in range(1, max_sweeps + 1):
        new = mdp.q_from_v(v).max(axis=1)
        delta = np.abs(new - v).max()
        v = new
        if delta < theta:
            return v, greedy_policy(mdp, v), sweep
    raise RuntimeError("value iteration did not converge")


def bellman_optimality_residual(mdp: FiniteMDP, v) -> float:
    """max_s |v(s) - max_a [R(s, a) + gamma sum P v]|: zero exactly when v = v*."""
    return float(np.abs(v - mdp.q_from_v(v).max(axis=1)).max())


def policy_arrows(pi, desc) -> list[str]:
    """Render a deterministic policy on a grid as arrows; H and G cells show their letter."""
    arrows = "^>v<"
    cols = len(desc[0])
    flat = "".join(desc)
    out = []
    for r in range(len(desc)):
        out.append("".join(flat[r * cols + c] if flat[r * cols + c] in "HG"
                           else arrows[int(np.argmax(pi[r * cols + c]))] for c in range(cols)))
    return out
