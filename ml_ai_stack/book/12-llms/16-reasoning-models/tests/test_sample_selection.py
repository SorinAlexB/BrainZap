import numpy as np
import pytest

from sample_selection import (Candidate, expected_first_valid_exponential, make_candidates, select_by_mean,
                              select_by_total, select_shortest_valid, selection_accuracy, simulate_first_valid)


def test_total_prefers_short_and_mean_prefers_confident():
    cands = [Candidate(False, 4, -1.0), Candidate(True, 12, -0.5), Candidate(False, 8, -0.9)]
    assert select_by_total(cands).length == 4          # -4.0 beats -6.0 and -7.2
    assert select_by_mean(cands).length == 12


def test_shortest_valid_skips_invalid():
    cands = [Candidate(True, 3, -1.0, valid=False), Candidate(True, 9, -1.0), Candidate(False, 5, -1.0)]
    assert select_shortest_valid(cands).length == 5
    assert select_shortest_valid([Candidate(True, 7, -1.0, valid=False), Candidate(True, 4, -1.0, valid=False)]).length == 4


def test_mean_beats_total_when_length_is_noise():
    total = selection_accuracy(select_by_total, 6, 0.5, 600)
    mean = selection_accuracy(select_by_mean, 6, 0.5, 600)
    assert mean > total + 0.1


def test_candidate_lengths_do_not_depend_on_correctness():
    rng = np.random.default_rng(0)
    cs = make_candidates(4000, 0.5, rng)
    a = np.mean([c.length for c in cs if c.correct]); b = np.mean([c.length for c in cs if not c.correct])
    assert abs(a - b) < 0.5


def test_first_valid_formula_special_cases():
    assert expected_first_valid_exponential(1, 1.0, 2.0) == pytest.approx(2.0)       # one sample, always valid
    assert expected_first_valid_exponential(5, 1.0, 2.0) == pytest.approx(2.0 / 5)    # min of n exponentials
    assert expected_first_valid_exponential(3, 0.0, 2.0) == float("inf")
    assert expected_first_valid_exponential(1, 0.4, 2.0) == pytest.approx(2.0)         # validity does not slow a lone sample


@pytest.mark.parametrize("n,v", [(2, 0.5), (4, 0.3), (8, 0.7)])
def test_formula_matches_simulation(n, v):
    exact = expected_first_valid_exponential(n, v, 3.0)
    sim = simulate_first_valid(n, v, 3.0, 200_000, seed=n)
    assert sim == pytest.approx(exact, rel=0.02)


def test_total_logprob_selects_shorter_answers():
    rng = np.random.default_rng(3)
    lens_total, lens_mean = [], []
    for _ in range(400):
        cs = make_candidates(6, 0.5, rng)
        lens_total.append(select_by_total(cs).length)
        lens_mean.append(select_by_mean(cs).length)
    assert np.mean(lens_total) < np.mean(lens_mean) - 2
