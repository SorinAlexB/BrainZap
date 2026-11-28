"""Reference solutions for the chapter 11.9 exercises.

Exercise 1 (code and written). Let each step go wrong with probability eps, after which the agent is lost for the rest
of the episode. The probability of being lost by step t is 1 - (1 - eps)^t, so the expected cost is the sum of these over t,
about eps T^2 / 2 when eps T is small. The cost grows with the square of the horizon, not linearly, because an early
mistake is paid for at every later step (Ross, Gordon and Bagnell 2011).
Exercise 2 (code and written). Ordinary importance sampling averages w_i r_i with w_i = pi(a_i) / beta(a_i); its mean is the
target policy's value exactly when beta(a) > 0 wherever pi(a) > 0. If beta almost never plays an action that pi plays often,
a few huge weights dominate and the variance explodes. The weighted version divides by the sum of the weights: it is biased
for small samples but has lower variance.
Exercise 3 (code and written). For one state with data distribution pi_beta, policy-sampling distribution mu and Bellman target
y_a, minimising alpha (sum_a mu_a Q_a - sum_a pi_beta_a Q_a) + 1/2 sum_a pi_beta_a (Q_a - y_a)^2 gives, setting the derivative to
zero, Q_a = y_a - alpha (mu_a / pi_beta_a - 1). Actions that mu favours more than the data does are pushed down, actions the data
favours more are pushed up, and with mu = pi_beta there is no change.
Exercise 4 (code and written). For the batch penalty mean(logsumexp(Q(s, .)) - Q(s, a_data)) the gradient with respect to
Q(s, a) is (softmax(Q(s, .))_a - 1[a = a_data]) / batch size. An action that never appears in the data has only the positive
term, so descent pushes its value down at a rate equal to its softmax probability; this is why high values at unsupported
actions are corrected.
Exercise 5 (code and written). With a table, regressing on (s, a) means averaging the targets of the samples for that pair. Each
round then equals one Bellman optimality update in the empirical model P_hat(s' | s, a) = N(s, a, s') / N(s, a), so tabular FQI
is value iteration on the model the data define. The difference appears with function approximation: pairs absent from the data
are filled in by the approximator, not by an empirical estimate.
"""
from __future__ import annotations

import numpy as np
import torch


def simulate_bc_cost(eps: float, horizon: int, n: int = 20000, seed: int = 0) -> float:
    """Monte Carlo estimate of the expected number of steps spent lost, with a per-step error probability eps."""
    rng = np.random.default_rng(seed)
    first_error = rng.geometric(eps, size=n)          # step at which the first mistake happens (1-based)
    lost_steps = np.clip(horizon - first_error + 1, 0, None)   # the mistake step itself and everything after counts
    return float(lost_steps.mean())


def importance_estimates(actions, rewards, pi_target, pi_behaviour) -> tuple[float, float]:
    """(ordinary, weighted) importance-sampling estimates of the target policy's expected reward on a bandit."""
    actions = np.asarray(actions)
    w = np.asarray(pi_target)[actions] / np.asarray(pi_behaviour)[actions]
    rewards = np.asarray(rewards, float)
    return float((w * rewards).mean()), float((w * rewards).sum() / w.sum())


def cql_single_state_minimiser(bellman, mu, pi_beta, alpha: float, steps: int = 3000, lr: float = 0.05) -> np.ndarray:
    """Numerically minimise the one-state CQL objective with Adam. Returns the optimal Q-vector."""
    bellman, mu, pi_beta = (torch.as_tensor(x, dtype=torch.float64) for x in (bellman, mu, pi_beta))
    q = torch.zeros_like(bellman, requires_grad=True)
    opt = torch.optim.Adam([q], lr=lr)
    for _ in range(steps):
        loss = alpha * ((mu * q).sum() - (pi_beta * q).sum()) + 0.5 * (pi_beta * (q - bellman) ** 2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return q.detach().numpy()


def cql_penalty_gradient(q_all: np.ndarray, a_data: np.ndarray) -> np.ndarray:
    """Closed-form gradient of mean(logsumexp(Q) - Q[a_data]) with respect to the (batch, actions) matrix Q."""
    q_all = np.asarray(q_all, float)
    e = np.exp(q_all - q_all.max(axis=1, keepdims=True))
    soft = e / e.sum(axis=1, keepdims=True)
    soft[np.arange(len(a_data)), a_data] -= 1.0
    return soft / len(a_data)


def tabular_fqi(data, n_states: int, n_actions: int, gamma: float, iterations: int = 100) -> np.ndarray:
    """Fitted Q iteration with a table: each round replaces Q(s, a) by the mean target over the samples of (s, a).

    Pairs absent from the data keep the value 0 (they are never read when every reachable pair is covered).
    """
    s, a, r, s2, d = (np.asarray(data[k], dtype=float if k in ("r", "done") else int) for k in ("s", "a", "r", "s2", "done"))
    Q = np.zeros((n_states, n_actions))
    count = np.zeros((n_states, n_actions))
    np.add.at(count, (s, a), 1.0)
    for _ in range(iterations):
        y = r + gamma * (1 - d) * Q[s2].max(axis=1)
        total = np.zeros((n_states, n_actions))
        np.add.at(total, (s, a), y)
        Q = np.where(count > 0, total / np.maximum(count, 1), 0.0)
    return Q


def empirical_model_value_iteration(data, n_states: int, n_actions: int, gamma: float, iterations: int = 100) -> np.ndarray:
    """Q-value iteration on the count model P_hat, R_hat defined by the data (terminal next states have value 0)."""
    s, a, r, s2, d = (np.asarray(data[k], dtype=float if k in ("r", "done") else int) for k in ("s", "a", "r", "s2", "done"))
    N = np.zeros((n_states, n_actions))
    np.add.at(N, (s, a), 1.0)
    counts = np.zeros((n_states, n_actions, n_states))
    np.add.at(counts, (s, a, s2), 1.0)
    rsum = np.zeros((n_states, n_actions))
    np.add.at(rsum, (s, a), r)
    term = np.zeros((n_states, n_actions, n_states))
    np.add.at(term, (s, a, s2), d)                       # 1 where the transition ended the episode
    seen = N > 0
    P_hat = np.where(seen[:, :, None], counts / np.maximum(N, 1)[:, :, None], 0.0)
    cont = np.where(counts > 0, 1.0 - term / np.maximum(counts, 1), 1.0)     # share of transitions that continue
    R_hat = np.where(seen, rsum / np.maximum(N, 1), 0.0)
    Q = np.zeros((n_states, n_actions))
    for _ in range(iterations):
        V = Q.max(axis=1)
        Q = np.where(seen, R_hat + gamma * (P_hat * cont * V[None, None, :]).sum(axis=2), 0.0)
    return Q
