"""Reference solutions for the chapter 9.11 exercises.

Exercise 1 (Lipman's OT path). With mu_t = t x1 and sigma_t = 1 - (1 - s) t,
x_t = sigma_t x0 + t x1, so dx_t/dt = x1 - (1 - s) x0. Substituting
x0 = (x - t x1) / sigma_t gives u_t(x | x1) = (x1 - (1 - s) x) / (1 - (1 - s) t).
At s = 0 this is (x1 - x) / (1 - t) = x1 - x0, the straight path of the chapter.

Exercise 2 (noise prediction to velocity). With x_t = (1 - t) x0 + t x1, the
data point is x1 = (x_t - (1 - t) x0) / t, so x1 - x0 = (x_t - x0) / t. Taking
E[. | x_t] gives v*(x, t) = (x - E[x0 | x_t = x]) / t for t > 0.

Exercise 3 (memorisation). If q is the empirical distribution of n points a_i,
p_t(x | a_i) = N(t a_i, (1-t)^2 I), the posterior over i is a softmax of
-||x - t a_i||^2 / (2 (1-t)^2), and u_t(x | a_i) = (a_i - x) / (1 - t). The
exact v* therefore carries noise onto the training points themselves: the
optimum of the training loss memorises. A network generalises only because it
cannot fit v* exactly (limited capacity, finite training, smooth inductive bias).

Exercise 5 (1-D Gaussian, exact flow and reflow). For x1 ~ N(m, s^2),
x(t) = t m + sigma_t z with sigma_t = sqrt((1-t)^2 + t^2 s^2) solves
dx/dt = v*(x, t): its derivative is m + sigma_t' z and
v*(x(t), t) = m + (t s^2 - (1 - t)) / sigma_t^2 * sigma_t z = m + sigma_t' z.
So the flow map is Phi(z) = m + s z, the monotone (optimal transport) map in
1-D. The path is curved (x(t) is not affine in t) unless s = 1. Reflow pairs
(z, m + s z) lie on straight lines x_t = t m + (1 + t (s - 1)) z, whose
velocity m + (s - 1) z written as a field is
v(x, t) = m + (s - 1) (x - t m) / (1 + t (s - 1)); one Euler step is exact.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


# ---------------------------------------------------------------- exercise 1

def ot_path(x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor, sigma_min: float) -> torch.Tensor:
    """x_t = (1 - (1 - sigma_min) t) x0 + t x1."""
    return (1 - (1 - sigma_min) * t)[:, None] * x0 + t[:, None] * x1


def ot_path_velocity(x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor, sigma_min: float) -> torch.Tensor:
    """d x_t / dt = x1 - (1 - sigma_min) x0 (it does not depend on t)."""
    return x1 - (1 - sigma_min) * x0


def ot_conditional_field(x: torch.Tensor, x1: torch.Tensor, t: torch.Tensor, sigma_min: float) -> torch.Tensor:
    """The same velocity written as a field of x: (x1 - (1 - sigma_min) x) / (1 - (1 - sigma_min) t)."""
    return (x1 - (1 - sigma_min) * x) / (1 - (1 - sigma_min) * t)[:, None]


# ---------------------------------------------------------------- exercise 2

def gaussian_x0_posterior_mean(mu: torch.Tensor, cov: torch.Tensor, x: torch.Tensor,
                               t: torch.Tensor) -> torch.Tensor:
    """E[x0 | x_t = x] for x0 ~ N(0, I), x1 ~ N(mu, cov): Cov(x0, x_t) = (1-t) I."""
    d = mu.numel()
    eye = torch.eye(d, dtype=cov.dtype)
    tt = t.to(cov.dtype)[:, None, None]
    c_t = (1 - tt) ** 2 * eye + tt ** 2 * cov
    r = (x - t[:, None] * mu)[:, :, None]
    return ((1 - tt) * torch.linalg.solve(c_t, r))[:, :, 0]


def velocity_from_eps(x: torch.Tensor, t: torch.Tensor, eps_hat: torch.Tensor) -> torch.Tensor:
    """Convert a noise prediction E[x0 | x_t] into a velocity: v = (x - eps_hat) / t."""
    return (x - eps_hat) / t[:, None]


# ---------------------------------------------------------------- exercise 3

def empirical_velocity(points: torch.Tensor):
    """The exact marginal velocity when the data distribution is the n given points."""
    def v_fn(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        s = (1 - t)[:, None]                                   # sigma_t, shape (n, 1)
        diff = x[:, None, :] - t[:, None, None] * points[None]  # x - t a_i, shape (n, m, d)
        d2 = (diff ** 2).sum(-1)
        w = torch.softmax(-d2 / (2 * s ** 2), dim=1)
        return (w @ points - x) / s
    return v_fn


# ---------------------------------------------------------------- exercise 4

def ot_pairing(x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
    """Permutation p minimising sum_i ||x0[i] - x1[p[i]]||^2 (Hungarian algorithm)."""
    cost = (torch.cdist(x0, x1) ** 2).numpy()
    rows, cols = linear_sum_assignment(cost)
    perm = np.empty(len(rows), dtype=np.int64)
    perm[rows] = cols
    return torch.from_numpy(perm)


def brute_force_pairing_cost(x0: torch.Tensor, x1: torch.Tensor) -> float:
    """Minimum total squared distance over all permutations (tiny n only)."""
    cost = (torch.cdist(x0, x1) ** 2).numpy()
    n = len(x0)
    return min(sum(cost[i, p[i]] for i in range(n)) for p in itertools.permutations(range(n)))


def train_cfm_ot(model: torch.nn.Module, data: torch.Tensor, steps: int = 1000, batch: int = 256,
                 lr: float = 3e-3, seed: int = 0) -> list[float]:
    """CFM training where every minibatch of noise is re-paired to the data by optimal transport."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    losses = []
    for _ in range(steps):
        x1 = data[torch.randint(0, len(data), (batch,), generator=g)]
        x0 = torch.randn(x1.shape, generator=g)
        x1 = x1[ot_pairing(x0, x1)]
        t = torch.rand(batch, generator=g)
        xt = (1 - t)[:, None] * x0 + t[:, None] * x1
        loss = ((model(xt, t) - (x1 - x0)) ** 2).sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
        losses.append(loss.item())
    return losses


# ---------------------------------------------------------------- exercise 5

def gaussian_flow_1d(m: float, s: float):
    """Exact marginal velocity for x0 ~ N(0, 1), x1 ~ N(m, s^2), and its trajectory x(t; z)."""
    def v_fn(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        tt = t[:, None]
        var = (1 - tt) ** 2 + tt ** 2 * s * s
        return m + (tt * s * s - (1 - tt)) / var * (x - tt * m)

    def trajectory(z: torch.Tensor, t: float) -> torch.Tensor:
        return t * m + math.sqrt((1 - t) ** 2 + t * t * s * s) * z

    return v_fn, trajectory


def reflow_velocity_1d(m: float, s: float):
    """Velocity of the straight lines joining z to Phi(z) = m + s z."""
    def v_fn(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        tt = t[:, None]
        return m + (s - 1) * (x - tt * m) / (1 + tt * (s - 1))
    return v_fn
