import math
from fractions import Fraction

import numpy as np
import pytest
from scipy import special, stats

from probability_basics import (at_least_one, birthday_exact, birthday_simulate, counts_to_probs,
                                dice_space, hypergeom_prob, monte_carlo_prob, n_choose_k,
                                n_permutations, prob_event, smallest_group_for, union_prob)
from probability_basics_solutions import (estimate_pi, heart_face_or_ace, others_needed_to_match_me,
                                          points_for_pi_error, prob_triple_birthday, rolls_needed,
                                          simulate_match_me, simulate_triple_birthday,
                                          smallest_group_for_triple)


def test_dice_totals_match_convolution_and_sum_to_one():
    space = dice_space(2)
    assert len(space) == 36
    probs = [prob_event(space, lambda w, t=t: sum(w) == t) for t in range(2, 13)]
    assert sum(probs) == 1
    one_die = np.ones(6) / 6
    assert np.allclose([float(p) for p in probs], np.convolve(one_die, one_die))


def test_inclusion_exclusion_two_dice():
    space = dice_space(2)
    a = prob_event(space, lambda w: w[0] == 6)
    b = prob_event(space, lambda w: w[1] == 6)
    ab = prob_event(space, lambda w: w == (6, 6))
    union = union_prob({frozenset("A"): a, frozenset("B"): b, frozenset("AB"): ab})
    assert union == prob_event(space, lambda w: 6 in w) == Fraction(11, 36)


def test_empty_space_rejected():
    with pytest.raises(ValueError):
        prob_event([], lambda w: True)


@pytest.mark.parametrize("n", range(0, 30))
def test_n_choose_k_matches_scipy(n):
    for k in range(-1, n + 2):
        assert n_choose_k(n, k) == special.comb(n, k, exact=True)
        assert n_permutations(n, k) == (math.perm(n, k) if 0 <= k <= n else 0)


def test_hypergeom_matches_scipy():
    dist = stats.hypergeom(M=52, n=4, N=5)
    for k in range(5):
        assert math.isclose(float(hypergeom_prob(k, 52, 4, 5)), dist.pmf(k), rel_tol=1e-12)
    dist = stats.hypergeom(M=30, n=12, N=10)
    assert sum(hypergeom_prob(k, 30, 12, 10) for k in range(11)) == 1
    assert all(math.isclose(float(hypergeom_prob(k, 30, 12, 10)), dist.pmf(k), rel_tol=1e-10)
               for k in range(11))


def test_monte_carlo_within_four_standard_errors():
    p, se = monte_carlo_prob(lambda rng, n: rng.integers(1, 7, size=(n, 2)),
                             lambda w: w.sum(axis=1) == 7, 200_000, seed=1)
    assert abs(p - 1 / 6) < 4 * se
    assert math.isclose(se, math.sqrt(p * (1 - p) / 200_000))


def test_at_least_one_matches_binomial_and_simulation():
    for p, n in [(1 / 6, 4), (1 / 36, 24), (0.3, 7)]:
        assert math.isclose(at_least_one(p, n), stats.binom.sf(0, n, p), rel_tol=1e-12)
    rng = np.random.default_rng(3)
    sim = (rng.integers(1, 7, size=(100_000, 4)) == 6).any(axis=1).mean()
    se = math.sqrt(0.5177 * 0.4823 / 100_000)
    assert abs(sim - at_least_one(1 / 6, 4)) < 4 * se


def test_birthday_known_values():
    assert abs(float(birthday_exact(23)) - 0.507297) < 1e-6
    assert birthday_exact(366) == 1
    assert birthday_exact(1) == 0
    assert smallest_group_for(0.5) == 23
    assert smallest_group_for(0.99) == 57


def test_birthday_exact_matches_product_formula_and_simulation():
    for k in [5, 23, 40]:
        direct = 1 - np.prod((365 - np.arange(k)) / 365)
        assert math.isclose(float(birthday_exact(k)), direct, rel_tol=1e-12)
        p = float(birthday_exact(k))
        sim = birthday_simulate(k, 50_000, seed=k)
        assert abs(sim - p) < 4 * math.sqrt(p * (1 - p) / 50_000)


def test_counts_to_probs():
    assert counts_to_probs([1, 1, 2]) == [0.25, 0.25, 0.5]
    with pytest.raises(ValueError):
        counts_to_probs([0, 0])


def test_exercise_1_heart_face_ace():
    by_count, by_formula = heart_face_or_ace()
    assert by_count == by_formula == Fraction(25, 52)


def test_exercise_2_rolls_needed():
    assert rolls_needed(0.5) == 4
    assert rolls_needed(0.9) == 13
    assert at_least_one(1 / 6, 12) < 0.9 <= at_least_one(1 / 6, 13)


def test_exercise_3_match_me():
    n = others_needed_to_match_me()
    assert n == 253
    assert 1 - (364 / 365) ** 252 < 0.5 <= 1 - (364 / 365) ** 253
    sim = simulate_match_me(253, 100_000, seed=0)
    assert abs(sim - (1 - (364 / 365) ** 253)) < 4 * math.sqrt(0.25 / 100_000)


def test_exercise_4_pi():
    est, se = estimate_pi(400_000, seed=0)
    assert abs(est - math.pi) < 4 * se
    n = points_for_pi_error(0.001)
    assert 2_690_000 < n < 2_700_000


def test_exercise_5_triple_birthday():
    assert smallest_group_for_triple() == 88
    assert prob_triple_birthday(2) == 0
    assert math.isclose(prob_triple_birthday(3), 1 / 365 ** 2, rel_tol=1e-9)
    p = prob_triple_birthday(88)
    sim = simulate_triple_birthday(88, 20_000, seed=5)
    assert abs(sim - p) < 4 * math.sqrt(p * (1 - p) / 20_000)
