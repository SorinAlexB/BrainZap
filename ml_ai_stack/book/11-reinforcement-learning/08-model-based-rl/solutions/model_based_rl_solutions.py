"""Reference solutions for the chapter 11.8 exercises.

Exercise 1 (code). Dyna-Q with zero planning steps is one-step Q-learning: the same real-step update, nothing else.
Exercise 2 (code). Sampling transitions from the exact model and applying Q-learning updates with step size 1/N(s, a)
is a stochastic version of value iteration; it converges to Q*.
Exercise 3 (code and written). The Dyna-Q+ bonus kappa sqrt(tau) exceeds a reward gap g once tau > (g / kappa)^2, so
a pair that has not been tried for that long becomes attractive in planning again and the agent re-tests it. A
shortcut that opens in the environment is found after about that many steps, plus the time to walk there.
Exercise 4 (code and written). For x' = a x the true k-step state is a^k x0 and the model's is a_hat^k x0, so the error
is |a^k - a_hat^k| |x0|. With a_hat = a + d and |a| < 1, |a_hat| < 1 the error stays bounded; if |a| >= 1 or |a_hat| > 1
it grows geometrically in k, because a small one-step error is multiplied by the dynamics at every later step.
Exercise 5 (code and written). The count estimate of each probability has standard deviation of order 1 / sqrt(n),
so the L1 error of the fitted rows scales like 1 / sqrt(n): quadrupling the data halves the error.
"""
from __future__ import annotations

import numpy as np

from model_based_rl import fit_tabular_model, sample_transitions, slippery_grid


def q_learning_steps(env, total_steps: int, alpha: float = 0.1, eps: float = 0.1, gamma: float = 0.95, seed: int = 0):
    """One-step Q-learning, written independently of dyna_q (same random-number order, so results can be compared)."""
    rng = np.random.default_rng(seed)
    Q = np.zeros((env.n_states, env.n_actions))
    s = env.reset()
    for _ in range(total_steps):
        if rng.random() < eps:
            a = int(rng.integers(env.n_actions))
        else:
            a = int(rng.choice(np.flatnonzero(Q[s] == Q[s].max())))
        s2, r, done = env.step(a)
        Q[s, a] += alpha * (r + (0.0 if done else gamma * Q[s2].max()) - Q[s, a])
        s = env.reset() if done else s2
    return Q


def sample_model_planning(P, R, terminal, gamma: float, updates: int, seed: int = 0) -> np.ndarray:
    """Q-learning updates on transitions sampled from the exact model, step size 1 / N(s, a)."""
    rng = np.random.default_rng(seed)
    S, A = R.shape
    Q, N = np.zeros((S, A)), np.zeros((S, A))
    live = np.flatnonzero(~terminal)
    for _ in range(updates):
        s, a = int(rng.choice(live)), int(rng.integers(A))
        s2 = int(rng.choice(S, p=P[s, a]))
        N[s, a] += 1
        target = R[s, a] + (0.0 if terminal[s2] else gamma * Q[s2].max())
        Q[s, a] += (target - Q[s, a]) / N[s, a]
    return Q


def steps_until_bonus_exceeds(kappa: float, gap: float) -> int:
    """Smallest integer tau with kappa * sqrt(tau) > gap."""
    tau = int((gap / kappa) ** 2)
    while kappa * np.sqrt(tau) <= gap:
        tau += 1
    return tau


def linear_model_error(a: float, a_hat: float, x0: float, k: int) -> float:
    """|a^k - a_hat^k| |x0|: error of a k-step open-loop prediction with a slightly wrong one-step model."""
    return float(abs(a**k - a_hat**k) * abs(x0))


def count_model_error(n: int, seeds: int = 10, grid: int = 4, slip: float = 0.2) -> float:
    """Mean L1 error between the fitted and true transition rows over non-terminal pairs, averaged over seeds."""
    P, R, terminal = slippery_grid(grid, slip)
    S, A = R.shape
    errs = []
    for seed in range(seeds):
        s, a, r, s2 = sample_transitions(P, R, n, seed)
        P_hat, _, _ = fit_tabular_model(s, a, r, s2, S, A)
        errs.append(np.abs(P_hat - P)[~terminal].sum(axis=2).mean())
    return float(np.mean(errs))
