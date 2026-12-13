"""Reinforcement learning with verifiable rewards on a toy reasoning task (chapter 12.16).

A "solution" has L steps. At each step the policy either does the right thing
(action 1) or makes a mistake (action 0), with P(right at step l) = sigmoid(theta[l]).
The final answer is correct only if every step is right. The reward is computed
by a program, never by a learned model: that is what "verifiable" means.
"""
from __future__ import annotations

import re

import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def success_probability(theta: np.ndarray) -> float:
    """P(all L steps right) = product of sigmoid(theta[l])."""
    return float(np.prod(sigmoid(theta)))


def exact_gradient(theta: np.ndarray) -> np.ndarray:
    """Gradient of success_probability with respect to theta.

    d/dtheta_l  prod_j s_j = (prod_j s_j) * (1 - s_l), using s' = s (1 - s).
    """
    s = sigmoid(theta)
    return np.prod(s) * (1 - s)


def sample_group(theta: np.ndarray, group: int, rng: np.random.Generator) -> np.ndarray:
    """Sample `group` attempts: a (group, L) array of 0/1 step outcomes."""
    return (rng.random((group, len(theta))) < sigmoid(theta)).astype(float)


def outcome_rewards(actions: np.ndarray) -> np.ndarray:
    """1 if every step is right, else 0: one number per attempt, known only at the end."""
    return actions.min(axis=1)


def advantages(rewards: np.ndarray, baseline: str = "leave_one_out", normalize: bool = False) -> np.ndarray:
    """Advantage of each attempt: its reward minus a baseline computed from the other attempts.

    "mean" subtracts the group mean (as in GRPO, plus optional division by the group
    standard deviation); "leave_one_out" subtracts the mean of the other G - 1 attempts,
    which keeps the gradient estimate exactly unbiased.
    """
    g = len(rewards)
    if baseline == "mean":
        adv = rewards - rewards.mean()
    elif baseline == "leave_one_out":
        adv = rewards - (rewards.sum() - rewards) / (g - 1)
    else:
        raise ValueError("baseline must be 'mean' or 'leave_one_out'")
    if normalize:
        adv = adv / (rewards.std() + 1e-8)
    return adv


def policy_gradient(theta: np.ndarray, actions: np.ndarray, adv: np.ndarray) -> np.ndarray:
    """REINFORCE estimate: mean over attempts of sum_l adv[g, l] * d log pi(a[g, l]) / d theta_l.

    For a Bernoulli with logit theta, d log pi(a) / d theta = a - sigmoid(theta).
    `adv` has shape (G,) (one advantage per attempt, shared by all steps: outcome
    reward) or (G, L) (one per step: process reward).
    """
    score = actions - sigmoid(theta)                    # (G, L)
    adv = adv if adv.ndim == 2 else adv[:, None]
    return (adv * score).mean(axis=0)


def train(theta0: np.ndarray, steps: int, lr: float, group: int, reward: str, seed: int) -> list[float]:
    """Gradient ascent on the success probability; returns it after every update.

    reward="outcome": one reward per attempt (1 only if all steps are right).
    reward="process": one reward per step (1 if that step is right), a perfect step-level verifier.
    """
    rng = np.random.default_rng(seed)
    theta = theta0.astype(float).copy()
    history = []
    for _ in range(steps):
        actions = sample_group(theta, group, rng)
        if reward == "outcome":
            adv = advantages(outcome_rewards(actions))
        elif reward == "process":
            adv = np.stack([advantages(actions[:, l]) for l in range(actions.shape[1])], axis=1)
        else:
            raise ValueError("reward must be 'outcome' or 'process'")
        theta = theta + lr * policy_gradient(theta, actions, adv)
        history.append(success_probability(theta))
    return history


ANSWER_RE = re.compile(r"answer\s*[:=]\s*(-?\d+)\s*$", re.IGNORECASE)


def extract_answer(completion: str) -> int | None:
    """The integer after the last 'Answer:' at the end of a completion, or None."""
    lines = [ln.strip() for ln in completion.strip().splitlines() if ln.strip()]
    if not lines:
        return None
    m = ANSWER_RE.search(lines[-1])
    return int(m.group(1)) if m else None


def verify_sum(completion: str, a: int, b: int) -> float:
    """Verifiable reward for the task 'compute a + b': 1.0 if the final answer is right, else 0.0."""
    return 1.0 if extract_answer(completion) == a + b else 0.0
