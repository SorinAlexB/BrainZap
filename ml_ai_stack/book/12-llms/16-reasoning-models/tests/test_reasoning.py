import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "solutions"))

from majority_vote import (answer_probs, best_of_n_accuracy, binary_majority_accuracy, compositions,
                           exact_vote_accuracy, pass_at_n, simulate_vote_accuracy)
from reasoning_solutions import mean_baseline_ratio, votes_needed, weighted_vote
from verifiable_rl import (advantages, exact_gradient, extract_answer, outcome_rewards, policy_gradient,
                           sample_group, sigmoid, success_probability, train, verify_sum)


def brute_force_vote(probs, n):
    """Enumerate every sequence of n answers; split ties evenly."""
    total = 0.0
    for seq in itertools.product(range(len(probs)), repeat=n):
        counts = [seq.count(a) for a in range(len(probs))]
        top = max(counts)
        if counts[0] == top:
            total += math.prod(probs[a] for a in seq) / counts.count(top)
    return total


@pytest.mark.parametrize("p,k,n", [(0.4, 3, 4), (0.5, 3, 5), (0.2, 4, 4), (0.7, 2, 6), (0.3, 5, 3)])
def test_exact_vote_matches_brute_force(p, k, n):
    probs = answer_probs(p, k, concentration=0.3)
    assert exact_vote_accuracy(probs, n) == pytest.approx(brute_force_vote(probs, n), abs=1e-12)


def test_answer_probs_sums_to_one_and_validates():
    for c in (0, 0.4, 1):
        assert answer_probs(0.35, 6, c).sum() == pytest.approx(1.0)
    with pytest.raises(ValueError):
        answer_probs(1.2, 3)
    with pytest.raises(ValueError):
        answer_probs(0.5, 1)


def test_compositions_count():
    assert len(list(compositions(6, 4))) == math.comb(6 + 3, 3)
    assert all(sum(c) == 6 for c in compositions(6, 4))


@pytest.mark.parametrize("p,n", [(0.6, 3), (0.7, 5), (0.3, 7), (0.55, 9)])
def test_binary_case_matches_closed_form(p, n):
    assert exact_vote_accuracy(answer_probs(p, 2), n) == pytest.approx(binary_majority_accuracy(p, n))


def test_binary_majority_three_votes_by_hand():
    assert binary_majority_accuracy(0.7, 3) == pytest.approx(0.7 ** 3 + 3 * 0.7 ** 2 * 0.3)
    with pytest.raises(ValueError):
        binary_majority_accuracy(0.7, 4)


def test_coin_flip_solver_gains_nothing_from_voting():
    for n in (1, 3, 9, 15):
        assert binary_majority_accuracy(0.5, n) == pytest.approx(0.5)


def test_voting_helps_above_half_and_hurts_below_for_two_answers():
    accs_hi = [binary_majority_accuracy(0.6, n) for n in (1, 3, 5, 9)]
    accs_lo = [binary_majority_accuracy(0.4, n) for n in (1, 3, 5, 9)]
    assert accs_hi == sorted(accs_hi) and accs_lo == sorted(accs_lo, reverse=True)


def test_scattered_wrong_answers_let_a_weak_solver_win():
    probs = answer_probs(0.3, 10)
    assert exact_vote_accuracy(probs, 15) > 0.7          # starts at 0.3
    peaked = answer_probs(0.3, 10, concentration=1.0)    # one wrong answer has 0.7
    assert exact_vote_accuracy(peaked, 15) < 0.1


def test_simulation_matches_exact():
    rng = np.random.default_rng(1)
    probs = answer_probs(0.35, 6, 0.2)
    for n in (1, 4, 7):                                  # includes an even n, with ties
        assert simulate_vote_accuracy(probs, n, 100_000, rng) == pytest.approx(exact_vote_accuracy(probs, n), abs=0.01)


def test_pass_at_n_and_best_of_n_limits():
    assert pass_at_n(0.4, 1) == pytest.approx(0.4)
    assert best_of_n_accuracy(0.4, 6, 1.0, 0.0) == pytest.approx(pass_at_n(0.4, 6))
    assert best_of_n_accuracy(0.4, 6, 0.7, 0.7) == pytest.approx(0.4)      # a verifier that ignores correctness
    assert best_of_n_accuracy(0.4, 6, 0.9, 0.2) < pass_at_n(0.4, 6)


def test_best_of_n_matches_brute_force():
    p, n, tpr, fpr = 0.4, 4, 0.8, 0.3
    cells = {(1, 1): p * tpr, (1, 0): p * (1 - tpr), (0, 1): (1 - p) * fpr, (0, 0): (1 - p) * (1 - fpr)}
    total = 0.0
    for seq in itertools.product(cells, repeat=n):
        pr = math.prod(cells[s] for s in seq)
        accepted = [s for s in seq if s[1]]
        pool = accepted if accepted else list(seq)
        total += pr * sum(s[0] for s in pool) / len(pool)
    assert best_of_n_accuracy(p, n, tpr, fpr) == pytest.approx(total)


THETA = np.array([0.5, -0.5, 1.0, 0.0])


def test_exact_gradient_matches_finite_differences():
    eps = 1e-6
    for l in range(len(THETA)):
        up, dn = THETA.copy(), THETA.copy()
        up[l] += eps
        dn[l] -= eps
        fd = (success_probability(up) - success_probability(dn)) / (2 * eps)
        assert exact_gradient(THETA)[l] == pytest.approx(fd, abs=1e-8)


def test_reinforce_leave_one_out_is_unbiased():
    rng = np.random.default_rng(0)
    est = np.mean([policy_gradient(THETA, a, advantages(outcome_rewards(a)))
                   for a in (sample_group(THETA, 8, rng) for _ in range(20000))], axis=0)
    assert est == pytest.approx(exact_gradient(THETA), abs=0.003)


def test_group_mean_baseline_is_biased_by_g_minus_1_over_g():
    ratio = mean_baseline_ratio(THETA, group=4, trials=50, seed=0)
    assert ratio == pytest.approx(np.full(len(THETA), 3 / 4))


def test_advantages_properties():
    r = np.array([1.0, 0.0, 0.0, 1.0, 0.0])
    assert advantages(r, "mean").sum() == pytest.approx(0.0)
    assert advantages(r, "mean", normalize=True).std() == pytest.approx(1.0, abs=1e-6)
    assert advantages(np.ones(4), "mean", normalize=True) == pytest.approx(np.zeros(4))   # no signal, no update
    with pytest.raises(ValueError):
        advantages(r, "median")


def test_training_improves_and_process_reward_is_faster():
    theta0 = np.zeros(5)
    out = np.mean([train(theta0, 100, 0.5, 16, "outcome", s) for s in range(5)], axis=0)
    proc = np.mean([train(theta0, 100, 0.5, 16, "process", s) for s in range(5)], axis=0)
    assert out[-1] > out[0] and proc[-1] > proc[0]
    assert proc[30] > out[30]
    with pytest.raises(ValueError):
        train(theta0, 1, 0.1, 4, "nope", 0)


def test_sigmoid_and_success_probability():
    assert sigmoid(np.array([0.0]))[0] == 0.5
    assert success_probability(np.zeros(3)) == pytest.approx(0.125)


def test_extract_and_verify():
    assert extract_answer("so 3 + 4 = 7\nAnswer: 7") == 7
    assert extract_answer("answer = -12  ") == -12
    assert extract_answer("the answer is 7 maybe") is None
    assert extract_answer("") is None
    assert verify_sum("Answer: 42", 17, 25) == 1.0
    assert verify_sum("Answer: 41", 17, 25) == 0.0
    assert verify_sum("Answer: 42\nand then some more text", 17, 25) == 0.0   # the answer must be the last line


def test_solutions():
    assert votes_needed(0.6, 2, 0.7) == 7
    assert votes_needed(0.4, 2, 0.5) is None
    assert votes_needed(0.3, 10, 0.7) is not None
    assert weighted_vote(["a", "b", "b", "a"], [0.9, 0.1, 0.2, 0.9]) == "a"
    assert weighted_vote(["x", "y", "y"], [1, 1, 1]) == "y"
    with pytest.raises(ValueError):
        weighted_vote([], [])


# ---------------------------------------------------------------- tree of thought (Step 8)

def _tot_fixture():
    import random
    from fractions import Fraction
    from tree_of_thought import Evaluator, Proposer, make_instances, tree_of_thought
    return random, Fraction, Evaluator, Proposer, make_instances, tree_of_thought


def test_tree_of_thought_solves_a_known_instance_with_a_perfect_evaluator_and_proposer():
    random, Fraction, Evaluator, Proposer, make_instances, tree_of_thought = _tot_fixture()
    state = tuple(Fraction(x) for x in (4, 7, 8, 8))          # (7 - 8/8) * 4 = 24
    rng = random.Random(0)
    assert tree_of_thought(state, Proposer(8, rng, skill=1.0), Evaluator(0.0, rng), beam=3, rng=rng)


def test_tree_of_thought_call_counter_matches_the_formula():
    random, Fraction, Evaluator, Proposer, make_instances, tree_of_thought = _tot_fixture()
    from tree_of_thought import expected_calls, solvable
    state = tuple(Fraction(x) for x in (1, 1, 2, 3))
    assert not solvable(state)                                # no early exit: the whole tree is searched
    rng = random.Random(0)
    prop, ev = Proposer(4, rng), Evaluator(0.0, rng)
    assert not tree_of_thought(state, prop, ev, beam=2, rng=rng)
    assert (prop.calls, ev.calls) == expected_calls(4, 2, 3)


def test_legal_moves_and_solvable_basics():
    from fractions import Fraction
    from tree_of_thought import apply_move, legal_moves, solvable
    s = (Fraction(2), Fraction(3))
    results = sorted(float(m[3]) for m in legal_moves(s))
    assert results == sorted([5.0, 6.0, -1.0, 1.0, 2 / 3, 3 / 2])
    assert all(len(apply_move(s, m)) == 1 for m in legal_moves(s))
    assert solvable((Fraction(4), Fraction(6))) and not solvable((Fraction(1), Fraction(1)))
    assert [m[2] for m in legal_moves((Fraction(0), Fraction(5))) if m[2] in {"/", "r/"}] == ["/"]    # 5 / 0 is never offered


def test_noisy_evaluator_flips_about_error_share():
    random, Fraction, Evaluator, Proposer, make_instances, tree_of_thought = _tot_fixture()
    from tree_of_thought import solvable
    state = (Fraction(4), Fraction(6))
    ev = Evaluator(0.3, random.Random(0))
    wrong = sum(ev.score(state) != float(solvable(state)) for _ in range(2000)) / 2000
    assert wrong == pytest.approx(0.3, abs=0.04) and ev.calls == 2000
