"""Chapter 3.2: conditional probability, Bayes' rule, and the classic traps.

Exact answers use fractions.Fraction where the inputs are fractions.
Simulations use a seeded numpy Generator.
"""
from __future__ import annotations

import itertools
from fractions import Fraction
from typing import Callable, Iterable, Sequence

import numpy as np


def conditional_prob(space: Sequence, a: Callable[[object], bool],
                     b: Callable[[object], bool]) -> Fraction:
    """P(A | B) = |A and B| / |B| on a finite space of equally likely outcomes."""
    n_b = sum(1 for w in space if b(w))
    if n_b == 0:
        raise ValueError("P(B) = 0: conditioning on an impossible event")
    return Fraction(sum(1 for w in space if a(w) and b(w)), n_b)


def total_probability(priors: Sequence[float], likelihoods: Sequence[float]) -> float:
    """Law of total probability: P(E) = sum_i P(E | H_i) P(H_i) over a partition H_1..H_n."""
    if len(priors) != len(likelihoods):
        raise ValueError("need one likelihood per hypothesis")
    return sum(p * l for p, l in zip(priors, likelihoods))


def bayes(priors: Sequence[float], likelihoods: Sequence[float]) -> list:
    """Posterior P(H_i | E) for every hypothesis in a partition.

    posterior_i = likelihood_i * prior_i / sum_j likelihood_j * prior_j
    """
    evidence = total_probability(priors, likelihoods)
    if evidence == 0:
        raise ValueError("the evidence has probability 0 under every hypothesis")
    return [p * l / evidence for p, l in zip(priors, likelihoods)]


def positive_predictive_value(prevalence: float, sensitivity: float, specificity: float) -> float:
    """P(disease | positive test).

    sensitivity = P(+ | disease), specificity = P(- | healthy).
    """
    return bayes([prevalence, 1 - prevalence], [sensitivity, 1 - specificity])[0]


def negative_predictive_value(prevalence: float, sensitivity: float, specificity: float) -> float:
    """P(healthy | negative test)."""
    return bayes([prevalence, 1 - prevalence], [1 - sensitivity, specificity])[1]


def posterior_after_tests(prevalence: float, sensitivity: float, specificity: float,
                          results: Iterable[bool]) -> float:
    """P(disease | a sequence of test results), updating one result at a time.

    Assumes the results are conditionally independent given the true status,
    which repeated runs of the same lab test often are not.
    """
    p = prevalence
    for positive in results:
        if positive:
            p = bayes([p, 1 - p], [sensitivity, 1 - specificity])[0]
        else:
            p = bayes([p, 1 - p], [1 - sensitivity, specificity])[0]
    return p


def likelihood_ratio_positive(sensitivity: float, specificity: float) -> float:
    """LR+ = P(+ | disease) / P(+ | healthy)."""
    return sensitivity / (1 - specificity)


def odds(p: float) -> float:
    """Odds p / (1 - p)."""
    return p / (1 - p)


def prob_from_odds(o: float) -> float:
    """Inverse of odds: o / (1 + o)."""
    return o / (1 + o)


def natural_frequencies(population: int, prevalence: float, sensitivity: float,
                        specificity: float) -> dict[str, float]:
    """Expected counts in a population: the 2 x 2 table behind a screening test."""
    sick = population * prevalence
    healthy = population - sick
    return {
        "true_pos": sick * sensitivity,
        "false_neg": sick * (1 - sensitivity),
        "false_pos": healthy * (1 - specificity),
        "true_neg": healthy * specificity,
    }


def simulate_screening(n: int, prevalence: float, sensitivity: float, specificity: float,
                       seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Simulate n people: returns (has_disease, test_positive) boolean arrays."""
    rng = np.random.default_rng(seed)
    sick = rng.random(n) < prevalence
    u = rng.random(n)
    positive = np.where(sick, u < sensitivity, u < 1 - specificity)
    return sick, positive


def monty_hall_exact(switch: bool, n_doors: int = 3) -> Fraction:
    """Exact P(win the car), host knowingly opens n_doors - 2 goat doors.

    Enumerates the joint space (car door, first pick, door left closed by the
    host) with its probabilities. The host never opens the picked door or the car.
    """
    win = Fraction(0)
    doors = range(n_doors)
    for car, pick in itertools.product(doors, doors):
        p_cp = Fraction(1, n_doors * n_doors)      # car and pick uniform, independent
        if car != pick:
            left = [car]                            # host must leave the car closed
        else:
            left = [d for d in doors if d != pick]  # any other door may stay closed
        for other in left:
            p = p_cp / len(left)
            final = other if switch else pick
            win += p * (final == car)
    return win


def monty_hall_simulate(switch: bool, n_trials: int, n_doors: int = 3, seed: int = 0) -> float:
    """Simulated P(win). The host leaves exactly one other door closed."""
    rng = np.random.default_rng(seed)
    car = rng.integers(0, n_doors, n_trials)
    pick = rng.integers(0, n_doors, n_trials)
    # If pick != car, the other closed door must be the car.
    # If pick == car, it is a uniformly random goat door; switching then loses.
    if switch:
        wins = pick != car
    else:
        wins = pick == car
    return float(wins.mean())


def monty_hall_play(switch: bool, n_trials: int, seed: int = 0) -> float:
    """Play the 3-door game literally, door by door, and return the win rate."""
    rng = np.random.default_rng(seed)
    wins = 0
    for _ in range(n_trials):
        car = int(rng.integers(3))
        pick = int(rng.integers(3))
        goats_to_open = [d for d in range(3) if d != pick and d != car]
        opened = goats_to_open[int(rng.integers(len(goats_to_open)))]
        if switch:
            pick = next(d for d in range(3) if d != pick and d != opened)
        wins += pick == car
    return wins / n_trials


def are_independent(space: Sequence, a: Callable[[object], bool],
                    b: Callable[[object], bool]) -> bool:
    """True if P(A and B) = P(A) P(B) exactly, on equally likely outcomes."""
    n = len(space)
    pa = Fraction(sum(1 for w in space if a(w)), n)
    pb = Fraction(sum(1 for w in space if b(w)), n)
    pab = Fraction(sum(1 for w in space if a(w) and b(w)), n)
    return pab == pa * pb
