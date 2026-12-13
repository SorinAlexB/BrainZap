import random

import numpy as np
import pytest

from comparative_limits import (acceptance_rate, bt_mm, bt_win_prob, cycle_win_matrix, kendall, pairs_needed,
                                ranking_quality, win_rate_vs_baseline)
from lexical_vs_quality import (edit_similarity, fuzzy_match, make_candidate, metric_scores, other_topic_word,
                                rank_correlations)


def test_edit_similarity_values():
    assert edit_similarity("kitten", "sitting") == pytest.approx(1 - 3 / 7)
    assert edit_similarity("abc", "abc") == 1.0 and edit_similarity("", "") == 1.0 and edit_similarity("abc", "xyz") == 0.0
    assert edit_similarity("the cat sat".split(), "the cat is".split()) == pytest.approx(2 / 3)


def test_fuzzy_match_threshold():
    assert fuzzy_match("Elefant", "elephant", 0.7) and not fuzzy_match("Elefant", "elephant", 0.8)
    assert fuzzy_match(" Paris ", "paris")


def test_candidates_quality_and_other_topic_word():
    rng = random.Random(0)
    ref = "the cold storm falls near the mist".split()
    same, q = make_candidate(ref, rng, p_syn=0.0, p_wrong=0.0)
    assert same == ref and q == 1.0
    syn, q = make_candidate(ref, rng, p_syn=1.0, p_wrong=0.0)
    assert q == 1.0 and all(a != b for a, b in zip(syn, ref) if b in ("cold", "storm", "falls", "mist"))
    wrong, q = make_candidate(ref, rng, p_syn=0.0, p_wrong=1.0)
    assert q == 0.0
    from toy_topics import WORD_TOPIC
    assert WORD_TOPIC[other_topic_word("storm", rng)] != "weather"


def test_synonym_paraphrase_scores_low_on_overlap_but_has_full_quality():
    rng = random.Random(1)
    ref = "the chilly sky freezes the forecast".split()
    para, q = make_candidate(ref, rng, 1.0, 0.0)
    assert q == 1.0 and metric_scores(para, ref)["ROUGE-1 F"] < 0.5


def test_lexical_metrics_correlate_only_partly_with_quality():
    rho = rank_correlations(n_refs=30, seed=2)
    assert all(0.0 < v < 0.8 for v in rho.values())


def test_pairs_needed():
    assert [pairs_needed(n) for n in (2, 5, 100)] == [1, 10, 4950]


def test_bt_mm_recovers_order_and_kendall():
    wins = np.array([[0, 80, 90], [20, 0, 70], [10, 30, 0]], dtype=float)
    s = bt_mm(wins)
    assert s[0] > s[1] > s[2] and abs(s.sum()) < 1e-9
    assert kendall(np.array([1, 2, 3]), np.array([3, 2, 1])) == -1.0 and kendall(np.arange(5), np.arange(5)) == 1.0


def test_close_pairing_ranks_at_least_as_well_as_random_on_average():
    skills = np.linspace(0, 2, 8)
    r = np.mean([ranking_quality(skills, "random", 150, s) for s in range(20)])
    c = np.mean([ranking_quality(skills, "close", 150, s) for s in range(20)])
    assert c >= r - 0.01 and c > 0.6


def test_intransitive_cycle_defeats_bradley_terry():
    wins = cycle_win_matrix(0.8, 400, seed=0)
    s = bt_mm(wins)
    pairs = [(0, 1), (1, 2), (2, 0)]
    empirical = [wins[i, j] / (wins[i, j] + wins[j, i]) for i, j in pairs]
    predicted = [bt_win_prob(s, i, j) for i, j in pairs]
    assert all(e > 0.7 for e in empirical)                       # every model beats the next one clearly
    assert max(abs(e - p) for e, p in zip(empirical, predicted)) > 0.2
    assert sum(p < 0.5 for p in predicted) >= 1                  # a strict order must call at least one pair wrongly


def test_win_rate_versus_absolute_bar():
    assert win_rate_vs_baseline(0, 0) == pytest.approx(0.5)
    assert win_rate_vs_baseline(1, 0) > 0.75 and acceptance_rate(1, 2) < 0.2
    rng = np.random.default_rng(0)
    a, b = rng.normal(1, 1, 200_000), rng.normal(0, 1, 200_000)
    assert (a > b).mean() == pytest.approx(win_rate_vs_baseline(1, 0), abs=0.01)
    assert (a >= 2).mean() == pytest.approx(acceptance_rate(1, 2), abs=0.01)
