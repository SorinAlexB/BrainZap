"""Reference solutions for the chapter 9.10 exercises.

Exercise 1. With T = 1000 the linear schedule's SNR drops below 1 at t = 260
and the cosine schedule's at t = 497 (alpha_bar = cos^2 of an angle that passes
pi/4 near the middle of the run, so it crosses 1/2 near t = T/2). The linear schedule spends about three quarters of its
steps at noise levels where the signal is weaker than the noise; the cosine
schedule spends half, keeping more steps at the low-noise end where fine
detail is formed.

Exercise 3. log p_t(x) = -1/2 (x - m)^T M^{-1} (x - m) + const with
m = sqrt(ab) mu and M = ab Sigma + (1 - ab) I, so grad log p_t = -M^{-1}(x - m)
and -sqrt(1 - ab) grad log p_t = sqrt(1 - ab) M^{-1} (x - m): the oracle.

Exercise 4. Given component k, x_t ~ N(sqrt(ab) m_k, v_k) with
v_k = ab s_k^2 + 1 - ab, and E[eps | x_t, k] = sqrt(1 - ab) (x_t - sqrt(ab) m_k) / v_k.
By the tower rule E[eps | x_t] = sum_k P(k | x_t) E[eps | x_t, k], where
P(k | x_t) is proportional to pi_k N(x_t; sqrt(ab) m_k, v_k). With the linear
schedule, 20,000 DDPM samples (seed 0) put 29.6% within 0.9 of -2 and 70.1%
within 1.5 of 1.5, matching the weights 0.3 and 0.7.

Exercise 5. eps is proportional to minus the score, so the guided eps is minus
the score of p(x|c)^(1+w) / p(x)^w, which is proportional to p(x|c) p(c|x)^w.
Guidance reweights the class-1 distribution by how confidently x is classified
as class 1. With the linear schedule and 20,000 samples (seed 0), w = 0 gives
mean 1.01, standard deviation 0.50 and 2.2% of samples below 0 (the class itself);
w = 3 gives mean 1.30, standard deviation 0.43 and no samples below 0: the
distribution is pushed away from class 0 and narrowed. Higher fidelity to the
class, less diversity.
"""
from __future__ import annotations

import math

import torch

from ddpm_toy import Schedule, gaussian_eps_oracle


def snr(sched: Schedule) -> torch.Tensor:
    """SNR(t) = alpha_bar_t / (1 - alpha_bar_t) for t = 1..T (index 0 is unused and set to inf)."""
    ab = sched.alpha_bars
    out = ab / (1 - ab)
    out[0] = float("inf")
    return out


def first_step_below(sched: Schedule, level: float = 1.0) -> int:
    """The first step t with SNR(t) < level."""
    s = snr(sched)
    return int(torch.nonzero(s < level)[0].item())


def predict_x0(x_t: torch.Tensor, eps: torch.Tensor, alpha_bar: float) -> torch.Tensor:
    """Invert x_t = sqrt(ab) x_0 + sqrt(1 - ab) eps for x_0."""
    return (x_t - math.sqrt(1 - alpha_bar) * eps) / math.sqrt(alpha_bar)


def score_autograd(mu: torch.Tensor, cov: torch.Tensor, alpha_bar: float, x: torch.Tensor) -> torch.Tensor:
    """grad_x log N(x; sqrt(ab) mu, ab cov + (1 - ab) I) by autograd."""
    m = math.sqrt(alpha_bar) * mu
    M = alpha_bar * cov + (1 - alpha_bar) * torch.eye(len(mu), dtype=cov.dtype)
    dist = torch.distributions.MultivariateNormal(m, M)
    x = x.detach().clone().requires_grad_(True)
    (g,) = torch.autograd.grad(dist.log_prob(x).sum(), x)
    return g


def mixture_eps_oracle(weights, means, stds, sched: Schedule):
    """E[eps | x_t] for 1-D data from sum_k w_k N(m_k, s_k^2); inputs x of shape (n, 1)."""
    w = torch.tensor(weights, dtype=torch.float64)
    m = torch.tensor(means, dtype=torch.float64)
    s = torch.tensor(stds, dtype=torch.float64)

    def eps_fn(x, t):
        ab = sched.alpha_bars[t].to(torch.float64)[:, None]       # (n, 1)
        v = ab * s ** 2 + (1 - ab)                                 # (n, K)
        mean = ab.sqrt() * m
        logp = torch.log(w) - 0.5 * torch.log(2 * math.pi * v) - 0.5 * (x.double() - mean) ** 2 / v
        r = torch.softmax(logp, dim=1)
        e_k = (1 - ab).sqrt() * (x.double() - mean) / v
        return (r * e_k).sum(dim=1, keepdim=True).to(x.dtype)

    return eps_fn


def guided_eps_fn(w: float, sched: Schedule):
    """Classifier-free guidance for class 1 of the two-class 1-D problem."""
    cond = gaussian_eps_oracle(torch.tensor([1.0], dtype=torch.float64),
                               torch.tensor([[0.25]], dtype=torch.float64), sched)
    uncond = mixture_eps_oracle([0.5, 0.5], [-1.0, 1.0], [0.5, 0.5], sched)

    def eps_fn(x, t):
        return (1 + w) * cond(x, t) - w * uncond(x, t)

    return eps_fn
