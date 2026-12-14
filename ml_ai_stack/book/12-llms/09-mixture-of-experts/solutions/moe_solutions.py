"""Solutions for chapter 12.9 exercises."""
from __future__ import annotations

import math

import torch

from moe_layer import expert_capacity, expert_params


def ffn_counts(d: int, d_ff: int, E: int, k: int) -> tuple[int, int, float]:
    """Exercise 1. For d = 1024, d_ff = 4096, E = 64, k = 2: one expert has 2*1024*4096 + 4096 + 1024 = 8,393,728
    parameters and the router 1024*64 = 65,536. Total = 64 * 8,393,728 + 65,536 = 537,264,128 and active =
    2 * 8,393,728 + 65,536 = 16,852,992, a ratio of 31.88: a little under E/k = 32 because the router is counted in
    both. Doubling E with k fixed doubles the total and leaves the active count nearly unchanged (only the router
    grows), so the ratio nearly doubles (63.5).
    """
    e = expert_params(d, d_ff)
    router = d * E
    total, active = E * e + router, k * e + router
    return total, active, total / active


def capacity_drops(idx: list[list[int]], E: int, cf: float) -> int:
    """Exercise 2. Capacity = ceil(cf * k * N / E); serve all first choices, then second choices, in token order.

    For the given example N = 8, k = 2, E = 4, cf = 1: capacity 4. First choices: expert 0 receives tokens 0, 1, 2, 3,
    6 (five of them), so token 6's first choice is dropped; expert 1 gets token 4; expert 2 token 5; expert 3 token 7.
    Second choices: expert 1 has 1 used, tokens 0, 1, 7 add three: full (4). Expert 2 has 1 used, tokens 2 and 6 add two
    (3). Expert 3 has 1 used, token 3 adds one (2). Expert 0 has 4 used, so the second choices of tokens 4 and 5 (to
    expert 0) are dropped. Total dropped: 3 of 16 assignments.
    """
    N, k = len(idx), len(idx[0])
    cap = expert_capacity(N, E, k, cf)
    used = [0] * E
    dropped = 0
    for r in range(k):
        for t in range(N):
            e = idx[t][r]
            if used[e] < cap:
                used[e] += 1
            else:
                dropped += 1
    return dropped


def balance_from_cv(f: torch.Tensor) -> float:
    """Exercise 3. If P_i = f_i then L = E * sum f_i^2. With mean m = 1/E and population variance v = mean(f^2) - m^2,
    sum f_i^2 = E (v + m^2) = E v + 1/E, so L = E^2 v + 1 = 1 + v / m^2 = 1 + CV(f)^2.
    The importance loss of Shazeer et al. is CV^2 of the total gate weight per expert, so it is the same penalty
    applied to soft gate totals instead of hard counts: zero when balanced, growing with the spread.
    """
    f = f.double()
    cv2 = f.var(unbiased=False) / f.mean() ** 2
    return float(1 + cv2)


def z_loss_grad(logits: torch.Tensor) -> torch.Tensor:
    """Exercise 4. d(z^2)/d(l_j) = 2 z p_j, averaged over the N tokens. The gradient step lowers every logit in
    proportion to z p_j, pulling log-sum-exp (the overall logit scale) towards zero: logits cannot grow without bound."""
    z = torch.logsumexp(logits, dim=-1, keepdim=True)
    return 2 * z * logits.softmax(-1) / logits.shape[0]


def expert_choice_route(logits: torch.Tensor, k: int, cf: float = 1.0) -> torch.Tensor:
    """Exercise 5. Each expert takes the c = ceil(cf*k*N/E) tokens with the largest router probability for it.
    Returns a bool (N, E) matrix. Every expert is exactly full; tokens may get zero, one or several experts.

    For iid random logits with N = 256, E = 8, k = 2, cf = 1 (seed 0), every token receives at least one expert and the
    largest number received is 4 (mean exactly k*cf = 2); a router with correlated, skewed scores would leave many
    tokens with none. It does not work as is for autoregressive generation: to decide which
    tokens an expert takes, it must compare all tokens of the batch, including future ones, so a token's routing
    would depend on later tokens (and on batch composition); at inference there may be one token at a time.
    """
    N, E = logits.shape
    c = math.ceil(cf * k * N / E)
    probs = logits.softmax(-1)
    chosen = probs.topk(c, dim=0).indices            # (c, E): token indices for each expert
    out = torch.zeros(N, E, dtype=torch.bool)
    out[chosen, torch.arange(E).expand(c, E)] = True
    return out
