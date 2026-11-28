import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from sklearn.metrics import cohen_kappa_score
from statsmodels.stats.proportion import proportion_confint

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "solutions"))

from code_eval import PROBLEMS, passes_tests
from contamination import build_index, flag_contaminated, light_edit, make_problem, overlap_fraction, word_ngrams
from eval_metrics import (bits_per_unit, best_f1, exact_match, expected_estimates, normalize_answer, pass_at_k,
                          pass_at_k_brute_force, perplexity, plug_in_pass_at_k, token_f1, wilson_interval)
from eval_solutions import (both_orders_record, bits_per_byte, exercise1_pass_at_k_by_hand,
                            exercise2_em_f1_by_hand, exercise5_unbiasedness_gap)
from judge_bias import (Answer, JudgeParams, cohen_kappa, inconsistency_rate, judge_accuracy, p_a_wins_single_order,
                        p_first_wins, score_a_both_orders, simulate_single_order)
from ngram_ppl import CharNgram


# ------------------------------------------------------------- perplexity
def test_perplexity_matches_torch_cross_entropy():
    g = torch.Generator().manual_seed(0)
    logits, targets = torch.randn(30, 50, generator=g), torch.randint(0, 50, (30,), generator=g)
    nll = F.cross_entropy(logits, targets, reduction="none").tolist()
    assert perplexity(nll) == pytest.approx(math.exp(F.cross_entropy(logits, targets).item()))


def test_perplexity_of_uniform_model_is_vocab_size():
    assert perplexity([math.log(27)] * 100) == pytest.approx(27)
    with pytest.raises(ValueError):
        perplexity([])


def test_bits_per_unit_is_independent_of_token_count():
    total = 123.4
    assert bits_per_unit(total, 100) == pytest.approx(total / math.log(2) / 100)
    assert bits_per_byte(total, "a" * 100) == pytest.approx(bits_per_unit(total, 100))
    assert bits_per_byte(total, "é" * 50) == pytest.approx(bits_per_unit(total, 100))   # 2 bytes each


def test_ngram_probabilities_sum_to_one_and_higher_order_fits_better():
    text = "the cat sat on the mat. the dog sat on the log. " * 20
    alphabet = "".join(sorted(set(text)))
    m = CharNgram(3, alphabet, k=0.1).fit(text)
    for ctx in ("th", "he", "zz"):
        assert sum(m.prob(ctx, ch) for ch in alphabet) == pytest.approx(1.0)
    assert perplexity(CharNgram(3, alphabet).fit(text).nlls(text)) < perplexity(CharNgram(1, alphabet).fit(text).nlls(text))
    with pytest.raises(ValueError):
        CharNgram(0, alphabet)


# ------------------------------------------------------------ EM and F1
def test_normalize_answer():
    assert normalize_answer("The  Eiffel Tower!") == "eiffel tower"
    assert normalize_answer("An apple, a day.") == "apple day"


def test_exact_match_multiple_golds():
    assert exact_match("Paris.", ["paris"]) == 1.0
    assert exact_match("the city of paris", ["Paris", "City of Paris"]) == 1.0
    assert exact_match("Lyon", ["Paris"]) == 0.0


def test_token_f1_cases():
    assert token_f1("red sports car", "red car") == pytest.approx(0.8)
    assert token_f1("blue", "red") == 0.0
    assert token_f1("", "") == 1.0
    assert token_f1("", "red") == 0.0
    assert token_f1("x y y", "y y z") == pytest.approx(2 / 3)     # repeated tokens count once per match
    assert token_f1("x y", "y x") == 1.0                                                      # order is ignored
    assert best_f1("Paris, France", ["Paris", "France"]) == pytest.approx(2 / 3)


# ---------------------------------------------------------------- pass@k
@pytest.mark.parametrize("n,c,k", [(5, 2, 3), (8, 0, 3), (8, 8, 4), (10, 3, 1), (10, 3, 7), (6, 5, 6), (7, 1, 2)])
def test_pass_at_k_matches_brute_force(n, c, k):
    correct = [True] * c + [False] * (n - c)
    assert pass_at_k(n, c, k) == pytest.approx(pass_at_k_brute_force(correct, k))
    assert pass_at_k(n, c, k) == pytest.approx(1 - math.comb(n - c, k) / math.comb(n, k))


def test_pass_at_k_edge_cases_and_monotonicity():
    assert pass_at_k(10, 0, 5) == 0.0
    assert pass_at_k(10, 10, 5) == 1.0
    assert pass_at_k(10, 6, 5) == 1.0                    # fewer than k wrong samples
    assert pass_at_k(20, 4, 1) == pytest.approx(0.2)    # pass@1 is the plain fraction correct
    vals = [pass_at_k(20, 4, k) for k in range(1, 21)]
    assert vals == sorted(vals)
    for bad in [(5, 6, 1), (5, 2, 0), (5, 2, 6)]:
        with pytest.raises(ValueError):
            pass_at_k(*bad)


def test_numerically_stable_for_large_n():
    assert 0.0 < pass_at_k(2000, 50, 100) < 1.0
    assert pass_at_k(2000, 50, 1) == pytest.approx(0.025)


@pytest.mark.parametrize("p,n,k", [(0.3, 10, 5), (0.1, 20, 3), (0.6, 8, 8)])
def test_unbiased_vs_plug_in(p, n, k):
    unbiased, plug = expected_estimates(p, n, k)
    assert unbiased == pytest.approx(1 - (1 - p) ** k)
    if k > 1:
        assert plug < unbiased                           # the plug-in underestimates, by convexity
    assert exercise5_unbiasedness_gap(p, n, k) < 1e-12


def test_plug_in_formula():
    assert plug_in_pass_at_k(10, 3, 2) == pytest.approx(1 - 0.7 ** 2)


# ------------------------------------------------------------ code tests
def test_candidates_pass_exactly_the_expected_tests():
    expected = {"is_even": [True, False, False, False], "second_largest": [True, False, False, True],
                "count_vowels": [True, False, False, False]}
    for name, prob in PROBLEMS.items():
        got = [passes_tests(src, "f", prob["cases"]) for src in prob["candidates"]]
        assert got == expected[name], name


def test_passes_tests_handles_errors():
    assert not passes_tests("def g(x):\n    return x", "f", [((1,), 1)])          # wrong name
    assert not passes_tests("def f(x):\n    return 1 / 0", "f", [((1,), 1)])      # runtime error
    assert not passes_tests("def f(x):\n    return x", "f", [((1, 2), 1)])        # wrong signature
    assert passes_tests("def f(x):\n    return x", "f", [((1,), 1), ((2,), 2)])


# ------------------------------------------------------------- Wilson CI
@pytest.mark.parametrize("s,n", [(80, 100), (0, 20), (20, 20), (7, 13), (800, 1000)])
def test_wilson_matches_statsmodels(s, n):
    lo, hi = wilson_interval(s, n)
    ref = proportion_confint(s, n, alpha=0.05, method="wilson")
    assert (lo, hi) == pytest.approx(ref, abs=1e-3)       # z = 1.96 here versus 1.959964 there


def test_wilson_validates():
    with pytest.raises(ValueError):
        wilson_interval(5, 0)
    with pytest.raises(ValueError):
        wilson_interval(6, 5)


# ----------------------------------------------------------------- judge
SAME = Answer(0.0, 100.0)


def test_position_bias_measured_and_removed_by_swapping():
    j = JudgeParams(skill=2.0, position_bias=0.6)
    assert p_a_wins_single_order(SAME, SAME, j) == pytest.approx(1 / (1 + math.exp(-0.6)))
    assert score_a_both_orders(SAME, SAME, j) == pytest.approx(0.5)
    assert inconsistency_rate(SAME, SAME, j) > 0.4


def test_unbiased_judge_is_consistent_for_clear_winner():
    j = JudgeParams(skill=50.0)
    good, bad = Answer(1.0, 100.0), Answer(0.0, 100.0)
    assert score_a_both_orders(good, bad, j) == pytest.approx(1.0, abs=1e-6)
    assert inconsistency_rate(good, bad, j) < 1e-6


def test_swapping_does_not_remove_length_bias():
    j = JudgeParams(skill=2.0, position_bias=0.6, length_bias=0.8)
    longer = Answer(0.0, 200.0)
    assert score_a_both_orders(longer, SAME, j) > 0.55


def test_score_is_antisymmetric_around_half():
    j = JudgeParams(skill=2.0, position_bias=0.6, length_bias=0.5)
    a, b = Answer(0.3, 80.0), Answer(0.1, 150.0)
    assert score_a_both_orders(a, b, j) + score_a_both_orders(b, a, j) == pytest.approx(1.0)


def test_simulation_matches_formula():
    j = JudgeParams(skill=2.0, position_bias=0.4, length_bias=0.3)
    a, b = Answer(0.2, 120.0), Answer(0.0, 90.0)
    est = simulate_single_order(a, b, j, 200_000, np.random.default_rng(0))
    assert est == pytest.approx(p_first_wins(a, b, j), abs=0.005)


def test_judge_accuracy_runs_both_modes():
    pairs = [(Answer(0.5, 100.0), Answer(0.0, 100.0))] * 3
    j = JudgeParams(skill=2.0, position_bias=0.6)
    assert judge_accuracy(pairs, j, both_orders=True) < judge_accuracy(pairs, j, both_orders=False)


def test_cohen_kappa_matches_sklearn():
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, 3, 200).tolist(), rng.integers(0, 3, 200).tolist()
    assert cohen_kappa(a, b) == pytest.approx(cohen_kappa_score(a, b))
    human = [1] * 90 + [0] * 10
    judge = [1] * 88 + [0] * 2 + [1] * 8 + [0] * 2
    assert cohen_kappa(human, judge) == pytest.approx(cohen_kappa_score(human, judge))
    assert cohen_kappa([1, 0, 1], [1, 0, 1]) == 1.0
    with pytest.raises(ValueError):
        cohen_kappa([], [])


def test_both_orders_record():
    r = both_orders_record([(True, True), (True, False), (False, False), (False, True)])
    assert r == {"win": 0.25, "tie": 0.5, "loss": 0.25}
    with pytest.raises(ValueError):
        both_orders_record([])


# -------------------------------------------------------- contamination
def test_ngrams_and_overlap():
    assert word_ngrams("a b c d", 2) == {("a", "b"), ("b", "c"), ("c", "d")}
    assert word_ngrams("a b", 3) == set()
    idx = build_index(["one two three four five"], 3)
    assert overlap_fraction("one two three four five", idx, 3) == 1.0
    assert overlap_fraction("one two three nine ten", idx, 3) == pytest.approx(1 / 3)
    assert overlap_fraction("hello there", idx, 3) == 0.0


def test_exact_leak_is_always_caught_and_clean_items_pass_at_a_high_threshold():
    rng = random.Random(0) if False else __import__("random").Random(0)
    test = [make_problem(rng) for _ in range(30)]
    train = [make_problem(rng) for _ in range(500)]
    index = build_index(train + test[:10], 13)
    flags = flag_contaminated(test, index, 13, threshold=0.5)
    assert all(flags[:10]) and not any(flags[10:])


def test_light_edits_evade_detection_more_as_rate_grows():
    import random
    rng = random.Random(0)
    test = [make_problem(rng) for _ in range(40)]
    caught = []
    for rate in (0.0, 0.1, 0.3):
        r = random.Random(1)
        index = build_index([light_edit(t, rate, r) for t in test], 8)
        caught.append(sum(flag_contaminated(test, index, 8, threshold=0.5)))
    assert caught[0] == 40 and caught[0] >= caught[1] >= caught[2] and caught[2] < 40


def test_light_edit_rate_extremes():
    import random
    rng = random.Random(0)
    assert light_edit("a b c", 0.0, rng) == "a b c"
    assert light_edit("a b c", 1.0, rng) == "well well well"


# ------------------------------------------------------------ exercises
def test_exercise_answers():
    assert exercise1_pass_at_k_by_hand() == pytest.approx(0.9)
    assert plug_in_pass_at_k(5, 2, 3) == pytest.approx(0.784)
    assert token_f1("red sports car", "red car") == pytest.approx(exercise2_em_f1_by_hand()["f1_extra_word"])
    assert exact_match("the red car", ["a red car"]) == exercise2_em_f1_by_hand()["em_articles"]


def test_exercise3_tokenizer_comparison():
    text = "a" * 1000
    a = bits_per_byte(250 * math.log(40), text)
    b = bits_per_byte(400 * math.log(20), text)
    assert a == pytest.approx(1.3305, abs=1e-3) and b == pytest.approx(1.7288, abs=1e-3)
    assert a < b                                  # A is better although its per-token perplexity is higher
