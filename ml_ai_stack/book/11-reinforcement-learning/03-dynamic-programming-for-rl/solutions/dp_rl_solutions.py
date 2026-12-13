"""Reference solutions for the chapter 11.3 exercises.

Exercise 2 (written). From ||v_{k+1} - v*|| <= gamma / (1 - gamma) ||v_{k+1} - v_k||,
an error below eps is guaranteed once the change is below
theta = eps (1 - gamma) / gamma. For eps = 1e-3 and gamma = 0.99 that is
about 1.01e-5, a hundred times smaller than the error you want.

Exercise 5 (written). For two vectors u, w and any state s,
|max_a x_a - max_a y_a| <= max_a |x_a - y_a| with x_a = r(s,a) + gamma P(s,a,:) u
and y_a likewise for w. Each |x_a - y_a| = gamma |P(s,a,:) (u - w)| <= gamma ||u - w||_inf,
so ||T* u - T* w||_inf <= gamma ||u - w||_inf. The same argument works for the
q-version (T q)(s,a) = r(s,a) + gamma sum_s2 P(s,a,s2) max_a2 q(s2,a2).
"""
from __future__ import annotations

import numpy as np

from dp_rl import FiniteMDP, frozen_lake, greedy_policy, FROZEN_LAKE_4X4


def gauss_seidel_evaluation(mdp: FiniteMDP, pi, theta: float = 1e-10):
    """In-place policy evaluation: each state's update uses values already updated this sweep."""
    pi = np.asarray(pi, dtype=float)
    P_pi = np.einsum("sa,sat->st", pi, mdp.P)
    r_pi = (pi * mdp.R).sum(axis=1)
    v = np.zeros(mdp.n_states)
    sweeps = 0
    while True:
        sweeps += 1
        delta = 0.0
        for s in range(mdp.n_states):
            new = r_pi[s] + mdp.gamma * P_pi[s] @ v
            delta = max(delta, abs(new - v[s]))
            v[s] = new
        if delta < theta:
            return v, sweeps


def theta_for_error(eps: float, gamma: float) -> float:
    """Change threshold that guarantees ||v - v*||_inf <= eps in value iteration."""
    return eps * (1 - gamma) / gamma


def modified_policy_iteration(mdp: FiniteMDP, m: int, theta: float = 1e-10, max_rounds: int = 100_000):
    """Greedy improvement followed by only m sweeps of evaluation. Returns (v, pi, rounds).

    m = 1 is value iteration; m -> infinity is policy iteration.
    """
    v = np.zeros(mdp.n_states)
    for rounds in range(1, max_rounds + 1):
        pi = greedy_policy(mdp, v)
        P_pi = np.einsum("sa,sat->st", pi, mdp.P)
        r_pi = (pi * mdp.R).sum(axis=1)
        old = v.copy()
        for _ in range(m):
            v = r_pi + mdp.gamma * P_pi @ v
        if np.abs(v - old).max() < theta:
            return v, greedy_policy(mdp, v), rounds
    raise RuntimeError("did not converge")


def max_success_probability(desc=FROZEN_LAKE_4X4, theta: float = 1e-13) -> float:
    """With gamma = 1 and reward 1 only at the goal, v*(start) is the best probability of reaching it."""
    mdp = frozen_lake(desc, slippery=True, gamma=1.0)
    v = np.zeros(mdp.n_states)
    while True:
        new = mdp.q_from_v(v).max(axis=1)
        if np.abs(new - v).max() < theta:
            return float(new["".join(desc).index("S")])
        v = new


def q_value_iteration(mdp: FiniteMDP, theta: float = 1e-10):
    """Iterate q <- R + gamma P max_a q. Returns (q, sweeps)."""
    q = np.zeros((mdp.n_states, mdp.n_actions))
    sweeps = 0
    while True:
        sweeps += 1
        new = mdp.R + mdp.gamma * mdp.P @ q.max(axis=1)
        if np.abs(new - q).max() < theta:
            return new, sweeps
        q = new
