"""Reference solutions for the chapter 8.8 exercises.

Exercise 1. An EMA that starts at 0 and sees a constant g has m_t = (1 - beta^t) g,
so it is within 1% once beta^t <= 0.01: t = 44 for beta = 0.9 and t = 4603 for
beta = 0.999. At t = 1, m_1 = (1 - b1) g and v_1 = (1 - b2) g^2; the corrections
divide by (1 - b1) and (1 - b2), leaving m_hat = g and v_hat = g^2, so the step is
lr * g / (|g| + eps).

Exercise 2. u_t is a maximum, not an average. Started at 0, the max with |g_t| + eps
is already at the scale of the current gradient after one step (u_1 = |g_1| + eps),
so it is not biased towards zero and needs no correction. Only m does.

Exercise 3. Let phi_t = theta_t + beta v_t. Then
phi_(t+1) = theta_t + v_(t+1) + beta v_(t+1) = phi_t - beta v_t + (1 + beta) v_(t+1)
          = phi_t + beta v_(t+1) - lr g_t, with g_t = grad f(phi_t).
With b = -v / lr: b_(t+1) = beta b_t + g_t and phi_(t+1) = phi_t - lr (g_t + beta b_(t+1)),
which is PyTorch's update applied to the stored parameter phi. PyTorch starts b_1 = g_1,
the same as beta * 0 + g_1, so the two sequences agree from the start.

Exercise 4. Scaling the loss by c scales every gradient by c, so m_hat scales by c and
sqrt(v_hat) by |c|: the ratio is unchanged as long as eps is negligible next to
sqrt(v_hat). Here the gradients start near 10 and 1 and shrink as x approaches 0, so
for c = 1e-3 they are still far above eps = 1e-8. When c * |gradient| is comparable to
1e-8 (c around 1e-8 or below), eps dominates the denominator, the step becomes
lr * m_hat / eps, which depends on c, and the paths separate.
"""
from __future__ import annotations

import math

import numpy as np

from optimizers_scratch import SGD, Adam, Optimizer, quadratic


def ema_bias(beta: float, t: int) -> float:
    return 1.0 - beta ** t


def steps_until_within(beta: float, tol: float) -> int:
    return math.ceil(math.log(tol) / math.log(beta) - 1e-12)


def first_adam_step(g: float, lr: float = 1e-3, betas: tuple[float, float] = (0.9, 0.999),
                    eps: float = 1e-8, bias_correction: bool = True) -> float:
    b1, b2 = betas
    m, v = (1 - b1) * g, (1 - b2) * g * g
    if bias_correction:
        m, v = m / (1 - b1), v / (1 - b2)
    return lr * m / (math.sqrt(v) + eps)


class Adamax(Optimizer):
    """Adam with v replaced by an exponentially weighted infinity norm (PyTorch's form)."""

    def __init__(self, params, lr: float = 2e-3, betas: tuple[float, float] = (0.9, 0.999),
                 eps: float = 1e-8, weight_decay: float = 0.0):
        super().__init__(params, lr)
        self.b1, self.b2 = betas
        self.eps, self.weight_decay = eps, weight_decay
        self.m = [np.zeros_like(p) for p in self.params]
        self.u = [np.zeros_like(p) for p in self.params]

    def _update(self, i, p, g):
        if self.weight_decay:
            g = g + self.weight_decay * p
        self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
        self.u[i] = np.maximum(self.b2 * self.u[i], np.abs(g) + self.eps)
        p -= self.lr / (1 - self.b1 ** self.t) * self.m[i] / self.u[i]


def nesterov_sutskever(grad, x0, lr: float, beta: float, steps: int) -> np.ndarray:
    theta = np.array(x0, dtype=float)
    v = np.zeros_like(theta)
    out = [theta + beta * v]
    for _ in range(steps):
        v = beta * v - lr * grad(theta + beta * v)
        theta = theta + v
        out.append(theta + beta * v)
    return np.array(out)


def path_gap(opt_name: str, c: float, steps: int = 200, lr: float = 0.05) -> float:
    make = {"adam": lambda p: Adam(p, lr=lr), "sgd": lambda p: SGD(p, lr=lr)}[opt_name]
    _, grad = quadratic([10.0, 1.0])
    paths = []
    for scale in (1.0, c):
        x = np.array([1.0, 1.0])
        opt = make([x])
        path = [x.copy()]
        for _ in range(steps):
            opt.step([scale * grad(x)])
            path.append(x.copy())
        paths.append(np.array(path))
    return float(np.abs(paths[0] - paths[1]).max())
