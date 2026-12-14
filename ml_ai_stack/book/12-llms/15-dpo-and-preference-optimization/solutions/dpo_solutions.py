"""Solutions to the exercises of chapter 12.15."""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from dpo_toy import TabularSeqPolicy, dpo_loss, ipo_loss, make_reward_table, optimal_policy_logprobs


def pair_numbers(pc: float, pr: float, rc: float, rr: float, beta: float) -> tuple[float, float, float]:
    """Exercise 1. (margin, loss, gradient weight).

    With policy (-10, -12), reference (-11, -11.5) and beta 0.1: log-ratios +1.0 and -0.5, margin
    0.1 * 1.5 = 0.15, loss -log sigmoid(0.15) = 0.620, weight sigmoid(-0.15) = 0.463. The pair is
    ranked correctly (positive margin), but only slightly, so the weight is still close to 1/2.
    """
    margin = beta * ((pc - rc) - (pr - rr))
    return margin, -F.logsigmoid(torch.tensor(margin)).item(), torch.sigmoid(torch.tensor(-margin)).item()


def optimal_bandit(ref_p: list[float], reward: list[float], beta: float) -> dict:
    """Exercise 2. pi*(y) = ref(y) exp(r/beta) / Z, and the objective at pi*, ref and uniform.

    With ref (.5, .3, .2), r (0, 1, 2), beta 1: Z = .5 + .3e + .2e^2 = 2.793 and pi* = (.179, .292, .529).
    """
    ref = torch.tensor(ref_p, dtype=torch.float64)
    r = torch.tensor(reward, dtype=torch.float64)
    w = ref * torch.exp(r / beta)
    Z = w.sum()
    star = w / Z

    def J(p: torch.Tensor) -> float:
        return float((p * r).sum() - beta * (p * (p / ref).log()).sum())

    return {"Z": float(Z), "star": star.tolist(), "J_star": J(star), "J_ref": J(ref),
            "J_uniform": J(torch.full((3,), 1 / 3, dtype=torch.float64)), "beta_logZ": float(beta * Z.log())}


def shift_invariance(R: torch.Tensor, shift: torch.Tensor) -> tuple[float, float]:
    """Exercise 3. Adding a per-prompt constant to the reward changes no pair probability and no pi*.

    Both numbers are zero up to rounding: pi* depends on r only through r/beta inside a softmax, and a
    constant per prompt cancels in the normalisation. Preference data (differences of rewards within a
    prompt) cannot determine the constant; only differences between responses are identifiable.
    """
    ref_logp = torch.log_softmax(torch.randn_like(R), dim=1)
    pairs_a, pairs_b = torch.triu_indices(R.shape[1], R.shape[1], offset=1)
    p0 = torch.sigmoid(R[:, pairs_a] - R[:, pairs_b])
    R2 = R + shift[:, None]
    p1 = torch.sigmoid(R2[:, pairs_a] - R2[:, pairs_b])
    s0 = optimal_policy_logprobs(ref_logp, R, 0.7)
    s1 = optimal_policy_logprobs(ref_logp, R2, 0.7)
    return float((p0 - p1).abs().max()), float((s0 - s1).abs().max())


def bandit_dpo_ipo(steps: int, beta: float = 1.0, lr: float = 0.05) -> dict:
    """Exercise 4. Deterministic preferences 2 > 1 > 0 on a 3-response bandit; reference (.5, .3, .2).

    DPO's margins keep growing and its KL to the reference grows without bound;
    IPO's margins settle at the target 1/2 (beta times 1/(2 beta)).
    """
    ref = torch.log(torch.tensor([0.5, 0.3, 0.2]))
    chosen = torch.tensor([1, 2, 2])
    rejected = torch.tensor([0, 0, 1])
    out = {}
    for name, fn in [("dpo", dpo_loss), ("ipo", ipo_loss)]:
        logits = ref.clone().requires_grad_(True)
        opt = torch.optim.SGD([logits], lr=lr)
        for _ in range(steps):
            lp = torch.log_softmax(logits, 0)
            loss = fn(lp[chosen], lp[rejected], ref[chosen], ref[rejected], beta)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            lp = torch.log_softmax(logits, 0)
            margins = (beta * ((lp[chosen] - ref[chosen]) - (lp[rejected] - ref[rejected]))).tolist()
            kl = float((lp.exp() * (lp - torch.log_softmax(ref, 0))).sum())
        out[name] = {"margins": margins, "kl": kl}
    return out


def dpo_logit_grad(policy: TabularSeqPolicy, ref: TabularSeqPolicy, data, beta: float) -> torch.Tensor:
    """Exercise 5. Explicit gradient of the mean DPO loss with respect to policy.logits.

    d loss / d log pi(y_w) = -beta * sigmoid(-margin) / N, and the opposite sign for y_l. Each log pi is a sum
    over positions of log_softmax(row)[token], whose derivative with respect to the row is onehot - softmax.
    """
    prompts, chosen, rejected = data
    with torch.no_grad():
        lc, lr_ = policy.log_prob(prompts, chosen), policy.log_prob(prompts, rejected)
        rc, rr = ref.log_prob(prompts, chosen), ref.log_prob(prompts, rejected)
        margin = beta * ((lc - rc) - (lr_ - rr))
        w = -beta * torch.sigmoid(-margin) / len(prompts)
        grad = torch.zeros_like(policy.logits)
        for resp, sign in ((chosen, 1.0), (rejected, -1.0)):
            for k in range(policy.L):
                rows = policy.prefix_index(resp, k)
                logits = policy.logits[prompts, rows]
                onehot = F.one_hot(resp[:, k], policy.V).float()
                contrib = (sign * w)[:, None] * (onehot - torch.softmax(logits, dim=-1))
                grad.index_put_((prompts, rows), contrib, accumulate=True)
    return grad
