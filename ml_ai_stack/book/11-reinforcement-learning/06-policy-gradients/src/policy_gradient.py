"""Policy-gradient methods from chapter 11.6: a softmax bandit with its exact gradient, and REINFORCE.

Policies are tabular softmax policies: pi(a | s) = softmax(theta[s])[a].
"""
from __future__ import annotations

import numpy as np


def softmax(z: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over the last axis."""
    z = np.asarray(z, dtype=float)
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def grad_log_softmax(theta: np.ndarray, a: int) -> np.ndarray:
    """Gradient of log softmax(theta)[a] with respect to theta: one_hot(a) - softmax(theta)."""
    g = -softmax(theta)
    g[a] += 1.0
    return g


# ---- a softmax bandit with a known exact gradient ----

def expected_return(theta: np.ndarray, means: np.ndarray) -> float:
    """J(theta) = sum_a pi(a) mu_a."""
    return float(softmax(theta) @ np.asarray(means, dtype=float))


def exact_bandit_gradient(theta: np.ndarray, means: np.ndarray) -> np.ndarray:
    """dJ/dtheta_k = pi_k (mu_k - J), from differentiating J(theta) = sum_a softmax(theta)_a mu_a."""
    pi = softmax(theta)
    means = np.asarray(means, dtype=float)
    return pi * (means - pi @ means)


def bandit_gradient_samples(theta: np.ndarray, means: np.ndarray, n: int, baseline: float = 0.0,
                            noise: float = 1.0, seed: int = 0) -> np.ndarray:
    """n one-sample REINFORCE estimates (R - baseline) * grad log pi(A), shape (n, k).

    The reward of arm a is Normal(means[a], noise**2). The baseline must not depend on the action taken.
    """
    rng = np.random.default_rng(seed)
    means = np.asarray(means, dtype=float)
    pi = softmax(theta)
    actions = rng.choice(len(means), size=n, p=pi)
    rewards = means[actions] + noise * rng.normal(size=n)
    grads = -np.tile(pi, (n, 1))
    grads[np.arange(n), actions] += 1.0
    return (rewards - baseline)[:, None] * grads


def train_bandit_reinforce(means, steps: int, lr: float = 0.1, baseline: str = "none", noise: float = 1.0,
                           seed: int = 0):
    """Stochastic gradient ascent on J with one-sample REINFORCE updates.

    baseline: 'none', or 'average' (running mean of past rewards, excluding the current one).
    Returns (theta, probability of the best arm after each step).
    """
    rng = np.random.default_rng(seed)
    means = np.asarray(means, dtype=float)
    theta = np.zeros(len(means))
    best = int(means.argmax())
    avg, p_best = 0.0, np.zeros(steps)
    for t in range(steps):
        pi = softmax(theta)
        a = int(rng.choice(len(means), p=pi))
        r = means[a] + noise * rng.normal()
        b = avg if baseline == "average" else 0.0
        theta += lr * (r - b) * grad_log_softmax(theta, a)
        avg += (r - avg) / (t + 1)
        p_best[t] = softmax(theta)[best]
    return theta, p_best


# ---- an episodic environment and REINFORCE ----

class GridWorld:
    """n x n grid. Start in the top-left corner, goal in the bottom-right corner.

    Every step costs -1; an episode ends at the goal or after max_steps (a time limit).
    Actions: 0 up, 1 right, 2 down, 3 left; moving into a wall leaves the agent where it is.
    """

    n_actions = 4
    moves = [(-1, 0), (0, 1), (1, 0), (0, -1)]

    def __init__(self, n: int = 4, max_steps: int = 30):
        self.n, self.max_steps = n, max_steps
        self.n_states = n * n
        self.goal = n * n - 1
        self.s, self.t = 0, 0

    def reset(self) -> int:
        self.s, self.t = 0, 0
        return self.s

    def step(self, action: int):
        r, c = divmod(self.s, self.n)
        dr, dc = self.moves[action]
        r, c = min(max(r + dr, 0), self.n - 1), min(max(c + dc, 0), self.n - 1)
        self.s = r * self.n + c
        self.t += 1
        return self.s, -1.0, self.s == self.goal, self.t >= self.max_steps and self.s != self.goal


def returns_to_go(rewards, gamma: float) -> np.ndarray:
    """G_t = r_t + gamma G_{t+1} for every t (rewards are R_1..R_T)."""
    g, out = 0.0, np.zeros(len(rewards))
    for t in range(len(rewards) - 1, -1, -1):
        g = rewards[t] + gamma * g
        out[t] = g
    return out


def run_episode(env, theta: np.ndarray, rng) -> tuple[list[int], list[int], list[float]]:
    """Sample one episode from the softmax policy. Returns (states, actions, rewards)."""
    s, states, actions, rewards = env.reset(), [], [], []
    while True:
        a = int(rng.choice(env.n_actions, p=softmax(theta[s])))
        s2, r, terminated, truncated = env.step(a)
        states.append(s), actions.append(a), rewards.append(r)
        s = s2
        if terminated or truncated:
            return states, actions, rewards


def reinforce(env, episodes: int, lr: float = 0.02, lr_v: float = 0.1, gamma: float = 1.0,
              baseline: bool = True, seed: int = 0):
    """REINFORCE (Williams 1992) with an optional learned state-value baseline V(s).

    Update after each episode, for every step t:
        theta[S_t] += lr * gamma**t * (G_t - V(S_t)) * grad log pi(A_t | S_t)
        V(S_t)     += lr_v * (G_t - V(S_t))
    Returns (theta, V, undiscounted return of each training episode).
    """
    rng = np.random.default_rng(seed)
    theta = np.zeros((env.n_states, env.n_actions))
    V = np.zeros(env.n_states)
    totals = np.zeros(episodes)
    for ep in range(episodes):
        states, actions, rewards = run_episode(env, theta, rng)
        totals[ep] = sum(rewards)
        G = returns_to_go(rewards, gamma)
        for t, (s, a) in enumerate(zip(states, actions)):
            adv = G[t] - (V[s] if baseline else 0.0)
            theta[s] += lr * gamma**t * adv * grad_log_softmax(theta[s], a)
            if baseline:
                V[s] += lr_v * (G[t] - V[s])
    return theta, V, totals


def greedy_episode_length(env, theta: np.ndarray) -> int:
    """Steps taken by the greedy (argmax) policy, or max_steps if it never reaches the goal."""
    s = env.reset()
    for _ in range(env.max_steps):
        s, _, terminated, truncated = env.step(int(theta[s].argmax()))
        if terminated or truncated:
            break
    return env.t
