"""Reference solutions for the chapter 3.2 exercises.

Exercise 1 (why they differ). "At least one girl" leaves three equally likely
outcomes GG, GB, BG; "the older is a girl" leaves only GG and GB.

Exercise 4 (why). Under a random host, seeing a goat is evidence that your first
pick was right: it happens with probability 1 if you picked the car and 1/2 if not.
That likelihood ratio of 2 exactly cancels the 1:2 prior odds, giving 1/2.

Exercise 5 (one tail). The two-headed coin gives a tail with probability 0, so
its likelihood, and therefore its posterior, becomes exactly 0 and stays 0.

Exercise 6 (proof). A is the disjoint union of (A and B) and (A and not B), so
P(A and not B) = P(A) - P(A and B) = P(A) - P(A)P(B) = P(A)(1 - P(B)) = P(A)P(not B).
So A and not-B are independent. Applying the same argument twice shows that
not-A and not-B are independent too.
"""
from __future__ import annotations

import itertools
from fractions import Fraction

import numpy as np

from bayes_rule import bayes, conditional_prob, negative_predictive_value, odds


def two_children() -> tuple[Fraction, Fraction]:
    """Exercise 1: (P(two girls | at least one girl), P(two girls | older child is a girl)).

    Assumes each child is independently a girl or a boy with probability 1/2.
    """
    space = list(itertools.product("GB", repeat=2))   # (older, younger)
    both = lambda w: w == ("G", "G")
    at_least_one = lambda w: "G" in w
    older = lambda w: w[0] == "G"
    return conditional_prob(space, both, at_least_one), conditional_prob(space, both, older)


def npv_example() -> float:
    """Exercise 2: P(healthy | negative) for prevalence 1%, sensitivity 0.90, specificity 0.91."""
    return negative_predictive_value(0.01, 0.90, 0.91)


def prevalence_for_ppv(target_ppv: float, sensitivity: float, specificity: float) -> float:
    """Exercise 3: the prevalence at which P(sick | +) equals target_ppv.

    Odds form: odds(target) = odds(prevalence) * LR+, so
    odds(prevalence) = odds(target) / LR+, then convert odds back to a probability.
    """
    lr = sensitivity / (1 - specificity)
    prior_odds = odds(target_ppv) / lr
    return prior_odds / (1 + prior_odds)


def monty_fall_exact() -> Fraction:
    """Exercise 4: P(win by switching | the randomly opened door showed a goat).

    The host opens one of your two unpicked doors uniformly at random, without
    knowing where the car is. By symmetry fix your pick as door 0.
    """
    win_and_goat = Fraction(0)
    goat_shown = Fraction(0)
    for car in range(3):
        for opened in (1, 2):
            p = Fraction(1, 3) * Fraction(1, 2)
            if opened == car:
                continue                      # car revealed: not the situation we condition on
            goat_shown += p
            other = 3 - opened                # the remaining unpicked door (1 + 2 = 3)
            win_and_goat += p * (other == car)
    return win_and_goat / goat_shown


def monty_fall_simulate(n_trials: int, seed: int = 0) -> float:
    """Exercise 4: simulated P(switch wins | goat shown), host opens at random."""
    rng = np.random.default_rng(seed)
    car = rng.integers(0, 3, n_trials)
    opened = rng.integers(1, 3, n_trials)          # door 1 or 2; you picked door 0
    goat = opened != car
    other = 3 - opened
    return float((other == car)[goat].mean())


COIN_HEADS = (0.5, 1.0, 0.25)   # fair, two-headed, biased toward tails


def coin_posterior(flips: list[int], priors=(1 / 3, 1 / 3, 1 / 3),
                   p_heads=COIN_HEADS) -> list[float]:
    """Exercise 5: posterior over the three coins after a list of flips (1 = heads).

    Updates one flip at a time, using each posterior as the next prior.
    """
    post = list(priors)
    for f in flips:
        like = [p if f == 1 else 1 - p for p in p_heads]
        post = bayes(post, like)
    return post


def coin_posterior_batch(heads: int, n: int, priors=(1 / 3, 1 / 3, 1 / 3),
                         p_heads=COIN_HEADS) -> list[float]:
    """Exercise 5: posterior from the count of heads, with the binomial likelihood."""
    from math import comb
    like = [comb(n, heads) * p ** heads * (1 - p) ** (n - heads) for p in p_heads]
    return bayes(list(priors), like)
