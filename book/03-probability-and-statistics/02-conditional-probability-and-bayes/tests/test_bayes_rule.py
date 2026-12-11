import math
from fractions import Fraction
from itertools import product

import numpy as np
import pytest
from scipy import stats
from sklearn.metrics import precision_score

from bayes_rule import (are_independent, bayes, conditional_prob, likelihood_ratio_positive,
                        monty_hall_exact, monty_hall_play, monty_hall_simulate,
                        natural_frequencies, negative_predictive_value, odds,
                        positive_predictive_value, posterior_after_tests, prob_from_odds,
                        simulate_screening, total_probability)
from bayes_rule_solutions import (coin_posterior, coin_posterior_batch, monty_fall_exact,
                                  monty_fall_simulate, npv_example, prevalence_for_ppv,
                                  two_children)

TWO_DICE = list(product(range(1, 7), repeat=2))


def test_conditional_prob_dice():
    assert conditional_prob(TWO_DICE, lambda w: w[0] == 6, lambda w: sum(w) == 8) == Fraction(1, 5)
    with pytest.raises(ValueError):
        conditional_prob(TWO_DICE, lambda w: True, lambda w: sum(w) == 13)


def test_independence_checks():
    assert are_independent(TWO_DICE, lambda w: w[0] == 6, lambda w: sum(w) == 7)
    assert not are_independent(TWO_DICE, lambda w: w[0] == 6, lambda w: sum(w) == 8)
    # disjoint events with positive probability are dependent
    assert not are_independent(TWO_DICE, lambda w: w[0] == 1, lambda w: w[0] == 2)


def test_bayes_exact_medical_test():
    post = bayes([Fraction(1, 100), Fraction(99, 100)], [Fraction(9, 10), Fraction(9, 100)])
    assert post[0] == Fraction(10, 109)
    assert sum(post) == 1
    t = natural_frequencies(10_000, 0.01, 0.90, 0.91)
    assert math.isclose(t["true_pos"] / (t["true_pos"] + t["false_pos"]), 10 / 109)
    assert math.isclose(sum(t.values()), 10_000)


def test_total_probability_and_errors():
    assert math.isclose(total_probability([0.01, 0.99], [0.9, 0.09]), 0.0981)
    with pytest.raises(ValueError):
        total_probability([0.5, 0.5], [1.0])
    with pytest.raises(ValueError):
        bayes([0.5, 0.5], [0.0, 0.0])


def test_ppv_against_simulation_and_sklearn():
    sick, pos = simulate_screening(400_000, 0.01, 0.90, 0.91, seed=3)
    ppv = positive_predictive_value(0.01, 0.90, 0.91)
    sim = sick[pos].mean()
    assert abs(sim - ppv) < 4 * math.sqrt(ppv * (1 - ppv) / pos.sum())
    assert math.isclose(precision_score(sick, pos), sim)
    npv = negative_predictive_value(0.01, 0.90, 0.91)
    assert abs((~sick[~pos]).mean() - npv) < 4 * math.sqrt(npv * (1 - npv) / (~pos).sum())


def test_odds_form_equals_bayes():
    for prev in [0.001, 0.01, 0.2, 0.7]:
        lr = likelihood_ratio_positive(0.9, 0.91)
        assert math.isclose(prob_from_odds(odds(prev) * lr), positive_predictive_value(prev, 0.9, 0.91))


def test_sequential_equals_batch_binomial():
    for k, m in [(2, 2), (1, 3), (0, 4), (3, 5)]:
        results = [True] * k + [False] * (m - k)
        seq = posterior_after_tests(0.01, 0.9, 0.91, results)
        batch = bayes([0.01, 0.99], [stats.binom.pmf(k, m, 0.9), stats.binom.pmf(k, m, 0.09)])[0]
        assert math.isclose(seq, batch, rel_tol=1e-10)


def test_monty_hall_exact_and_simulated():
    assert monty_hall_exact(True) == Fraction(2, 3)
    assert monty_hall_exact(False) == Fraction(1, 3)
    for n in [4, 10, 100]:
        assert monty_hall_exact(True, n) == Fraction(n - 1, n)
    se = math.sqrt(2 / 9 / 20_000)
    assert abs(monty_hall_play(True, 20_000, seed=2) - 2 / 3) < 4 * se
    assert abs(monty_hall_play(False, 20_000, seed=3) - 1 / 3) < 4 * se
    assert abs(monty_hall_simulate(True, 200_000, n_doors=10, seed=4) - 0.9) < 4 * math.sqrt(0.09 / 200_000)


def test_exercise_1_two_children():
    assert two_children() == (Fraction(1, 3), Fraction(1, 2))


def test_exercise_2_npv():
    assert math.isclose(npv_example(), 9009 / 9019)


def test_exercise_3_prevalence_for_half():
    prev = prevalence_for_ppv(0.5, 0.9, 0.91)
    assert math.isclose(prev, 1 / 11)
    assert math.isclose(positive_predictive_value(prev, 0.9, 0.91), 0.5)


def test_exercise_4_monty_fall():
    assert monty_fall_exact() == Fraction(1, 2)
    sim = monty_fall_simulate(300_000, seed=0)
    assert abs(sim - 0.5) < 4 * math.sqrt(0.25 / 200_000)


def test_exercise_5_coins():
    flips = [1, 1, 0, 1]
    seq = coin_posterior(flips)
    batch = coin_posterior_batch(3, 4)
    assert np.allclose(seq, batch)
    assert seq[1] == 0.0
    assert math.isclose(sum(seq), 1.0)
    # all heads: the two-headed coin dominates
    assert coin_posterior([1] * 10)[1] > 0.99
