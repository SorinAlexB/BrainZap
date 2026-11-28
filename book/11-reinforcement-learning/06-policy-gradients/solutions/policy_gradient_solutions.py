"""Reference solutions for the chapter 11.6 exercises.

Exercise 1 (by hand). means = (3, 1, 0), theta = 0: pi = (1/3, 1/3, 1/3), J = 4/3,
and the exact gradient is pi_k (mu_k - J) = (1/3)(5/3, -1/3, -4/3) = (5/9, -1/9, -4/9).
Summing over arms, E[R (e_A - pi)] = sum_a pi_a mu_a (e_a - pi) is exactly the gradient
of J = sum_a pi_a mu_a, because d pi_a / d theta = pi_a (e_a - pi).

Exercise 2 (written). The best constant baseline weights each arm by pi_a ||e_a - pi||^2,
so it is not J(theta) in general: it is closer to the mean reward of the arms whose score
vectors are long, that is, the arms that are rarely taken. J is close to the best
choice but not equal to it.

Exercise 3 (written). With a baseline vector b the expected estimate is
grad J - pi * (b - pi . b), because E[b_A (e_A - pi)] = pi * b - pi (pi . b). The bias is
zero if and only if b is constant. With b = means the whole expected gradient is zero: the
policy would never move, because the mean reward of the arm is exactly the signal.

Exercise 4 (written). The full return puts rewards from before step t in front of the
score of A_t. Their expected contribution is zero, so the mean is unchanged, but they add
noise: the variance is larger.

Exercise 5 (written). Differentiating sum_tau p(tau) R(tau) and using grad p = p grad log p
gives the score-function form, so the two functions agree on every parameter.
"""
from __future__ import annotations

import numpy as np
import torch

from policy_gradient import GridWorld, exact_bandit_gradient, grad_log_softmax, returns_to_go, run_episode, softmax


# ---- exercise 1 ----

def expected_estimate(theta: np.ndarray, means: np.ndarray) -> np.ndarray:
    """E[R (e_A - pi)] by exact summation over the arms."""
    pi = softmax(theta)
    means = np.asarray(means, dtype=float)
    return sum(pi[a] * means[a] * grad_log_softmax(theta, a) for a in range(len(means)))


# ---- exercise 2 ----

def total_variance(theta: np.ndarray, means: np.ndarray, b: float, sigma: float = 1.0) -> float:
    """Sum over coordinates of the variance of (R - b)(e_A - pi), R ~ Normal(mu_A, sigma^2)."""
    pi = softmax(theta)
    means = np.asarray(means, dtype=float)
    second = sum(pi[a] * ((means[a] - b) ** 2 + sigma**2) * np.sum(grad_log_softmax(theta, a) ** 2)
                 for a in range(len(means)))
    mean_vec = exact_bandit_gradient(theta, means)       # the baseline does not change the mean
    return float(second - mean_vec @ mean_vec)


def best_constant_baseline(theta: np.ndarray, means: np.ndarray) -> float:
    """The b that minimises total_variance: sum_a pi_a mu_a w_a / sum_a pi_a w_a with w_a = ||e_a - pi||^2."""
    pi = softmax(theta)
    means = np.asarray(means, dtype=float)
    w = np.array([np.sum(grad_log_softmax(theta, a) ** 2) for a in range(len(means))])
    return float((pi * means * w).sum() / (pi * w).sum())


# ---- exercise 3 ----

def expected_estimate_with_baseline(theta: np.ndarray, means: np.ndarray, b: np.ndarray) -> np.ndarray:
    """E[(R - b_A)(e_A - pi)] with an action-dependent baseline vector b."""
    pi = softmax(theta)
    means, b = np.asarray(means, dtype=float), np.asarray(b, dtype=float)
    return sum(pi[a] * (means[a] - b[a]) * grad_log_softmax(theta, a) for a in range(len(means)))


# ---- exercise 4 ----

def episode_gradient(env: GridWorld, theta: np.ndarray, rng, to_go: bool = True) -> np.ndarray:
    """One-episode estimate of the gradient of the undiscounted return, shape of theta."""
    states, actions, rewards = run_episode(env, theta, rng)
    G = returns_to_go(rewards, 1.0) if to_go else np.full(len(rewards), sum(rewards))
    g = np.zeros_like(theta)
    for t, (s, a) in enumerate(zip(states, actions)):
        g[s] += G[t] * grad_log_softmax(theta[s], a)
    return g


def compare_estimators(n: int, seed: int = 0) -> dict[str, tuple[np.ndarray, float]]:
    """Mean gradient and total variance for the return-to-go and the full-return estimators."""
    env = GridWorld()
    theta = np.zeros((env.n_states, env.n_actions))
    out = {}
    for name, to_go in [("to_go", True), ("full", False)]:
        rng = np.random.default_rng(seed)
        gs = np.array([episode_gradient(env, theta, rng, to_go).ravel() for _ in range(n)])
        out[name] = (gs.mean(axis=0), float(gs.var(axis=0).sum()))
    return out


# ---- exercise 5 ----

def _trajectories():
    return [(a, b) for a in (0, 1) for b in (0, 1)]


def exact_gradient_autograd(theta: np.ndarray, r1: np.ndarray, r2: np.ndarray) -> np.ndarray:
    """Gradient of J = sum over the four trajectories of p(tau) R(tau), by torch autograd."""
    th = torch.tensor(theta, dtype=torch.float64, requires_grad=True)
    pi = torch.softmax(th, dim=1)
    J = sum(pi[0, a] * pi[1 + a, b] * (float(r1[a]) + float(r2[a][b])) for a, b in _trajectories())
    J.backward()
    return th.grad.numpy()


def score_function_gradient(theta: np.ndarray, r1: np.ndarray, r2: np.ndarray) -> np.ndarray:
    """Sum over trajectories of p(tau) R(tau) grad log p(tau), with the closed-form softmax score."""
    pi = softmax(theta)
    grad = np.zeros_like(theta, dtype=float)
    for a, b in _trajectories():
        p = pi[0, a] * pi[1 + a, b]
        score = np.zeros_like(grad)
        score[0] = grad_log_softmax(theta[0], a)
        score[1 + a] = grad_log_softmax(theta[1 + a], b)
        grad += p * (r1[a] + r2[a][b]) * score
    return grad
