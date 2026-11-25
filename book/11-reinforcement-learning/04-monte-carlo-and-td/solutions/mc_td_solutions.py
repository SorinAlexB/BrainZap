"""Reference solutions for the chapter 11.4 exercises.

Exercise 1 (by hand). V(C) = V(D) = 0.5. Step C -> D with reward 0:
delta = 0 + 0.5 - 0.5 = 0, no change. Step D -> E: delta = 0 + V(E) - V(D) = 0
when V(E) = 0.5 too. Step E -> right exit with reward 1: delta = 1 + 0 - 0.5 = 0.5,
so V(E) becomes 0.5 + 0.1 * 0.5 = 0.55. On the first episode only the last
state before the exit changes: information flows back one state per episode.

Exercise 4 (written). Batch MC minimizes squared error to the observed
returns, so it converges to each state's average return in the batch. Batch
TD converges to the values of the maximum-likelihood Markov model of the
batch (the "certainty-equivalence" estimate): estimate transition probabilities
and rewards from counts, then solve that model's Bellman equation exactly.
"""
from __future__ import annotations

import numpy as np

from mc_td import CliffWalking, generate_episode


def td_errors(states, rewards, V, gamma: float = 1.0, terminal_last: bool = True) -> np.ndarray:
    """delta_t = r_{t+1} + gamma V(s_{t+1}) - V(s_t) for t = 0..T-1.

    `states` has T + 1 entries (the last one is where the episode ended), `rewards` has T.
    If terminal_last, the value of the final state is taken as 0.
    """
    V = np.asarray(V, dtype=float)
    out = np.zeros(len(rewards))
    for t, r in enumerate(rewards):
        nxt = 0.0 if (terminal_last and t == len(rewards) - 1) else V[states[t + 1]]
        out[t] = r + gamma * nxt - V[states[t]]
    return out


def mc_error_from_td_errors(deltas, gamma: float) -> np.ndarray:
    """G_t - V(S_t) = sum_k gamma^k delta_{t+k}, for every t, computed backwards."""
    out = np.zeros(len(deltas))
    acc = 0.0
    for t in range(len(deltas) - 1, -1, -1):
        acc = deltas[t] + gamma * acc
        out[t] = acc
    return out


def first_visit_mc(env, episodes: int, gamma: float = 1.0, n_states: int = 7) -> np.ndarray:
    """First-visit Monte Carlo with sample averages. Returns V (terminal states 0)."""
    total, count = np.zeros(n_states), np.zeros(n_states)
    for _ in range(episodes):
        ep = generate_episode(env)
        g, first_return = 0.0, {}
        for s, r in reversed(ep):
            g = r + gamma * g
            first_return[s] = g                     # overwritten until the earliest visit remains
        for s, g in first_return.items():
            total[s] += g
            count[s] += 1
    return np.divide(total, count, out=np.zeros(n_states), where=count > 0)


def batch_mc(batch, n_states: int = 7, gamma: float = 1.0) -> np.ndarray:
    """Converged batch Monte Carlo (every-visit): the average return observed from each state."""
    total, count = np.zeros(n_states), np.zeros(n_states)
    for ep in batch:
        g = 0.0
        for s, r in reversed(ep):
            g = r + gamma * g
            total[s] += g
            count[s] += 1
    return np.divide(total, count, out=np.zeros(n_states), where=count > 0)


def batch_td(batch, n_states: int = 7, alpha: float = 0.01, tol: float = 1e-10, gamma: float = 1.0,
             terminals=(0, 6), max_iters: int = 100_000) -> np.ndarray:
    """Batch TD(0): sum the TD updates over the whole batch, apply them, repeat until they vanish."""
    V = np.full(n_states, 0.5)
    V[list(terminals)] = 0.0
    transitions = []
    for ep in batch:
        for t, (s, r) in enumerate(ep):
            s2 = ep[t + 1][0] if t + 1 < len(ep) else None
            transitions.append((s, r, s2))
    for _ in range(max_iters):
        inc = np.zeros(n_states)
        for s, r, s2 in transitions:
            inc[s] += r + (0.0 if s2 is None else gamma * V[s2]) - V[s]
        V += alpha * inc
        if np.abs(inc).max() < tol:
            return V
    raise RuntimeError("batch TD did not converge")


def certainty_equivalence(batch, n_states: int = 7, gamma: float = 1.0) -> np.ndarray:
    """Values of the maximum-likelihood Markov reward process fitted to the batch."""
    counts = np.zeros((n_states, n_states + 1))     # last column = "episode ended"
    rew = np.zeros(n_states)
    visits = np.zeros(n_states)
    for ep in batch:
        for t, (s, r) in enumerate(ep):
            visits[s] += 1
            rew[s] += r
            counts[s, ep[t + 1][0] if t + 1 < len(ep) else n_states] += 1
    seen = visits > 0
    P = np.zeros((n_states, n_states))
    P[seen] = counts[seen, :n_states] / visits[seen, None]
    r_mean = np.divide(rew, visits, out=np.zeros(n_states), where=seen)
    V = np.zeros(n_states)
    idx = np.flatnonzero(seen)
    V[idx] = np.linalg.solve(np.eye(len(idx)) - gamma * P[np.ix_(idx, idx)], r_mean[idx])
    return V


def expected_sarsa(env, episodes: int, alpha: float = 0.5, eps: float = 0.1, gamma: float = 1.0, seed: int = 0):
    """Target r + gamma * sum_a pi(a|s') Q(s', a) under the epsilon-greedy policy. Returns (Q, totals)."""
    rng = np.random.default_rng(seed)
    Q = np.zeros((env.n_states, env.n_actions))
    totals = np.zeros(episodes)
    nA = env.n_actions
    for ep in range(episodes):
        s = env.reset()
        while True:
            if rng.random() < eps:
                a = int(rng.integers(nA))
            else:
                a = int(rng.choice(np.flatnonzero(Q[s] == Q[s].max())))
            s2, r, done = env.step(a)
            totals[ep] += r
            if done:
                target = r
            else:
                best = np.flatnonzero(Q[s2] == Q[s2].max())
                pi = np.full(nA, eps / nA)
                pi[best] += (1 - eps) / len(best)
                target = r + gamma * pi @ Q[s2]
            Q[s, a] += alpha * (target - Q[s, a])
            if done:
                break
            s = s2
    return Q, totals
