"""Reference solutions for the chapter 16.5 exercises.

Exercise 1 (written). Adding a constant c to every reward leaves every
difference r(a) - r(b) unchanged, so every Bradley-Terry probability and the
loss are unchanged. Only rankings and gaps are identified by comparison data.

Exercise 2 (written). With 0 failures in 300 tests, the 95% upper bound is
1 - 0.05**(1/300) = 0.00993, about 1%, close to 3/300. Seeing 0 failures in
300 tests therefore cannot support a claim of "below 0.1%".

Exercise 4 (written). With df = 5 the true reward still peaks (near n = 64 in
our run, about 1.15) and then declines, but later and less (about 0.7 at
n = 4096, against about 0 for df = 1.5). Spurious scores that are large
compared with the spread of true rewards are rarer, so it takes a much larger
n before the maximum is decided by an error rather than by quality.

Exercise 5 (written). Goodhart with heavy-tailed error: the maximum of many
proxy scores is increasingly decided by the largest error, which says nothing
about true quality. Mitigations: a KL penalty or early stopping, a larger
reward model and more data (a smaller error), an ensemble of reward models
scored pessimistically, and a held-out check with fresh human labels.
"""
from __future__ import annotations

import numpy as np

from alignment_toy import (bradley_terry_prob, fit_reward_model,
                           kl_divergence, kl_regularised_policy)


def shift_invariance_gap(r_a, r_b, c: float) -> float:
    """Absolute change in P(a beats b) when both rewards are shifted by c."""
    return float(abs(bradley_terry_prob(r_a + c, r_b + c) - bradley_terry_prob(r_a, r_b)))


def failure_free_tests_needed(max_failure_rate: float, confidence: float = 0.95) -> int:
    """Smallest n such that 0 failures in n tests proves rate < max_failure_rate."""
    if not 0 < max_failure_rate < 1:
        raise ValueError("max_failure_rate must be in (0, 1)")
    n = int(np.ceil(np.log(1 - confidence) / np.log(1 - max_failure_rate)))
    return n


def beta_for_kl_budget(pi_ref, rewards, kl_budget: float, lo: float = 1e-3,
                       hi: float = 1e3, iters: int = 80) -> float:
    """Find beta whose optimal policy has KL(pi || pi_ref) = kl_budget.

    KL decreases as beta grows, so bisect (on a log scale) between lo and hi.
    """
    for _ in range(iters):
        mid = np.sqrt(lo * hi)
        kl = kl_divergence(kl_regularised_policy(pi_ref, rewards, mid), pi_ref)
        if kl > kl_budget:
            lo = mid
        else:
            hi = mid
    return float(np.sqrt(lo * hi))


def reward_model_with_ties(winners, losers, tie_a, tie_b, steps: int = 500):
    """Fit a reward model from clear winners plus tied pairs.

    Each tied pair is added in both orders. Under Bradley-Terry the two
    copies pull the margin in opposite directions, and the loss is minimised
    when the two rewards are equal, so ties push the model toward equal scores.
    """
    w_all = np.vstack([winners, tie_a, tie_b])
    l_all = np.vstack([losers, tie_b, tie_a])
    return fit_reward_model(w_all, l_all, steps=steps)
