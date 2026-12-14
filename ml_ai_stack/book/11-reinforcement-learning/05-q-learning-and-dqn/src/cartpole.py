"""CartPole: balance a pole on a cart, from the standard equations of motion.

Same physics, constants, start distribution and termination rules as the
classic control task of Barto, Sutton and Anderson (1983), in the frictionless
form used by Gymnasium's CartPole-v1. State: (x, x_dot, theta, theta_dot), with
theta = 0 upright and positive theta leaning to the right. Action 0 pushes the
cart left with 10 N, action 1 pushes it right.
"""
from __future__ import annotations

import math

import numpy as np

GRAVITY = 9.8
MASS_CART = 1.0
MASS_POLE = 0.1
TOTAL_MASS = MASS_CART + MASS_POLE
HALF_LENGTH = 0.5            # distance from the pivot to the pole's centre of mass
POLE_MASS_LENGTH = MASS_POLE * HALF_LENGTH
FORCE_MAG = 10.0
TAU = 0.02                   # seconds per step
THETA_LIMIT = 12 * 2 * math.pi / 360    # 12 degrees
X_LIMIT = 2.4


def accelerations(state, force: float) -> tuple[float, float]:
    """(x_acc, theta_acc) for a cart with a uniform pole, no friction."""
    _, _, theta, theta_dot = state
    cos, sin = math.cos(theta), math.sin(theta)
    temp = (force + POLE_MASS_LENGTH * theta_dot**2 * sin) / TOTAL_MASS
    theta_acc = (GRAVITY * sin - cos * temp) / (HALF_LENGTH * (4.0 / 3.0 - MASS_POLE * cos**2 / TOTAL_MASS))
    x_acc = temp - POLE_MASS_LENGTH * theta_acc * cos / TOTAL_MASS
    return x_acc, theta_acc


class CartPole:
    """reset(seed) -> obs; step(action) -> (obs, reward, terminated, truncated)."""

    n_actions = 2
    obs_dim = 4

    def __init__(self, max_steps: int = 500, seed: int = 0):
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        self.state = np.zeros(4)
        self.t = 0

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.state = self.rng.uniform(-0.05, 0.05, size=4)
        self.t = 0
        return self.state.astype(np.float32)

    def step(self, action: int):
        x, x_dot, theta, theta_dot = self.state
        force = FORCE_MAG if action == 1 else -FORCE_MAG
        x_acc, theta_acc = accelerations(self.state, force)
        # explicit Euler integration, as in the original task
        x, x_dot = x + TAU * x_dot, x_dot + TAU * x_acc
        theta, theta_dot = theta + TAU * theta_dot, theta_dot + TAU * theta_acc
        self.state = np.array([x, x_dot, theta, theta_dot])
        self.t += 1
        terminated = bool(abs(x) > X_LIMIT or abs(theta) > THETA_LIMIT)
        truncated = self.t >= self.max_steps and not terminated
        return self.state.astype(np.float32), 1.0, terminated, truncated
