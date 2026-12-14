"""Reference solutions for the chapter 12.14 exercises.

Exercise 1 (by hand). P(y_w > y_l) = sigma(2 - 0.5) = sigma(1.5) = 0.818,
so the loss on this pair is -log 0.818 = 0.201. Adding 10 to both scores
leaves the difference, hence the probability and the loss, unchanged:
Bradley-Terry scores are identified only up to an additive constant.
The gradient of the loss with respect to r_w is -(1 - sigma(1.5)) = -0.182
(gradient descent raises r_w) and with respect to r_l is +0.182.
"""
from __future__ import annotations

import torch


def label_noise_ceiling(true_gap: torch.Tensor) -> float:
    """Exercise 2. Best achievable accuracy on Bradley-Terry labels: mean sigma(|gap|).

    For one pair the label agrees with the better answer with probability
    sigma(|gap|), and predicting the better answer is the best any model can do.
    """
    return float(torch.sigmoid(true_gap.abs()).mean())


def discounted_returns(rewards: torch.Tensor, gamma: float = 1.0) -> torch.Tensor:
    """Exercise 3. G_t = sum_k gamma^k r_{t+k} for every position of (n, T) rewards."""
    out = torch.zeros_like(rewards)
    running = torch.zeros(rewards.shape[0])
    for t in reversed(range(rewards.shape[1])):
        running = rewards[:, t] + gamma * running
        out[:, t] = running
    return out


def kl_estimators(logp: torch.Tensor, ref_logp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exercise 4. Per-sample estimators of KL(pi || pi_ref) for samples drawn from pi.

    k1 = log pi - log pi_ref (unbiased, can be negative, higher variance).
    k3 = (rho - 1) - log rho with rho = pi_ref / pi (unbiased, always >= 0);
    this is the estimator GRPO uses for its KL term.
    """
    log_rho = ref_logp - logp
    k1 = -log_rho
    k3 = torch.expm1(log_rho) - log_rho
    return k1, k3
