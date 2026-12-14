"""Reference solutions for the chapter 16.3 exercises.

Exercise 1 (written). Neighbouring datasets here differ in ONE record's value.
Count of records with a property: changing one record changes the count by at
most 1, so sensitivity 1 and Laplace scale 1/epsilon. Sum of values clipped to
[0, B]: sensitivity B. Mean of n values in [lo, hi]: one value moves the sum by
at most hi - lo, so the mean moves by at most (hi - lo) / n; scale
(hi - lo) / (n * epsilon). The mean needs n to be public; if n itself is
private you must also spend budget on it.

Exercise 2 (written). The flip protocol reports the truth with probability p
and the opposite with probability 1 - p. For any report r, the ratio
P(r | x = yes) / P(r | x = no) is p/(1-p) or (1-p)/p, so epsilon = ln(p/(1-p)).
p = 0.75 gives ln 3, the same as the coin-flip protocol of the chapter.

Exercise 3 (written). Laplace noise with scale 1/eps_i has standard deviation
sqrt(2)/eps_i. With basic composition the per-query eps_i is total/k, so we
need sqrt(2) * k / total <= std.

Exercise 5 (written). An attack can have a modest AUC and still identify a
few records with near certainty, which shows up as a high TPR at a very low
FPR. Averages hide that, so report TPR at a fixed low FPR (Carlini et al. 2022).

Exercise 6 (written). One client's clipped update has norm at most `clip`, so
adding or removing a client changes the SUM of updates by at most `clip`, and
the average by at most clip / m, treating m as fixed and public (divide by the
expected or fixed number of clients, not the realised count). Noise of standard deviation sigma * clip / m
on the average is therefore the Gaussian mechanism with noise multiplier sigma.
If the server samples clients at random, a client is in a round only with some
probability, and subsampling amplifies privacy exactly as in DP-SGD, so the
accountant can report a smaller epsilon for the same sigma.
"""
from __future__ import annotations

import math

import numpy as np

from dp_mechanisms import dp_sgd_epsilon


def laplace_scale_for_mean(n: int, lo: float, hi: float, epsilon: float) -> float:
    """Laplace scale that makes the mean of n values in [lo, hi] epsilon-DP."""
    return (hi - lo) / (n * epsilon)


def rr_flip_epsilon(p: float) -> float:
    """epsilon of 'tell the truth with probability p, lie with 1 - p' (p > 1/2)."""
    if not 0.5 < p < 1:
        raise ValueError("p must be in (0.5, 1)")
    return math.log(p / (1 - p))


def rr_flip_estimate(reports: np.ndarray, p: float) -> float:
    """Unbiased estimate of the true yes-rate: E[report] = (1-p) + (2p-1) pi."""
    return (float(np.mean(reports)) - (1 - p)) / (2 * p - 1)


def max_queries(total_epsilon: float, max_std: float) -> int:
    """Largest k so that k Laplace-noised counts (sensitivity 1), each given
    epsilon total/k under basic composition, all have std <= max_std."""
    return int(math.floor(total_epsilon * max_std / math.sqrt(2)))


def sigma_for_epsilon(q: float, steps: int, delta: float, target_epsilon: float) -> float:
    """Smallest noise multiplier whose DP-SGD epsilon is <= target (bisection;
    epsilon decreases as sigma grows)."""
    lo, hi = 0.3, 1.0
    while dp_sgd_epsilon(q, hi, steps, delta) > target_epsilon:
        hi *= 2
        if hi > 1e4:
            raise ValueError("target epsilon unreachable")
    for _ in range(40):
        mid = (lo + hi) / 2
        if dp_sgd_epsilon(q, mid, steps, delta) > target_epsilon:
            lo = mid
        else:
            hi = mid
    return hi


def tpr_at_fpr(loss_members: np.ndarray, loss_non: np.ndarray, fpr: float) -> float:
    """TPR of the best loss-threshold attack whose false-positive rate is <= fpr."""
    k = int(np.floor(fpr * len(loss_non) + 1e-9))
    # predict member when loss < t. With t the k-th smallest (0-based) non-member loss, at most k
    # non-members have loss < t, so FPR <= k / n <= fpr; any larger threshold admits k + 1 or more.
    t = np.inf if k >= len(loss_non) else np.sort(loss_non)[k]
    return float((loss_members < t).mean())


def dp_fedavg_aggregate(W: np.ndarray, client_weights: list[np.ndarray], clip: float,
                        sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Clip each client's update (W_k - W) to L2 norm `clip`, average the clipped
    updates, add N(0, (sigma * clip / m)^2) to every coordinate, apply to W."""
    m = len(client_weights)
    total = np.zeros_like(W)
    for Wk in client_weights:
        d = Wk - W
        norm = np.linalg.norm(d)
        total += d * min(1.0, clip / max(norm, 1e-12))
    noise = rng.normal(0.0, sigma * clip / m, size=W.shape)
    return W + total / m + noise
