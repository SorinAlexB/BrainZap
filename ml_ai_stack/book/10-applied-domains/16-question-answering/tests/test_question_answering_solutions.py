import random
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "solutions"))
from question_answering_solutions import (best_span_vectorized, max_over_references, recall_at_k,
                                          reciprocal_rank_fusion, sliding_windows)
from question_answering import BM25, best_span, exact_match, f1_score, make_people, passage_for, tokenize


def test_max_over_references():
    assert max_over_references("lyon", ["paris", "Lyon"], exact_match) == 1.0
    assert max_over_references("city of lyon", ["lyon", "the city of lyon"], f1_score) == 1.0


def test_recall_at_k():
    people = make_people(50, seed=1)
    rng = random.Random(0)
    bm = BM25([tokenize(passage_for(p, rng)) for p in people])
    qs = [f"what does {p['name']} do for a living ?" for p in people]
    assert recall_at_k(bm, qs, list(range(50)), 1) == 1.0


def test_sliding_windows_cover_everything():
    w = sliding_windows(250, 100, 60)
    assert w[0] == (0, 100) and w[-1][1] == 250
    covered = set()
    for a, b in w:
        covered |= set(range(a, b))
    assert covered == set(range(250))
    assert sliding_windows(40, 100, 60) == [(0, 40)]


def test_vectorized_span_matches_loops():
    rng = np.random.default_rng(0)
    for _ in range(50):
        s, e = rng.normal(size=30), rng.normal(size=30)
        assert best_span_vectorized(s, e, 5, 30)[0] == best_span(s, e, 5, 30)[0]


def test_rrf():
    assert reciprocal_rank_fusion([[1, 2, 3], [3, 1, 2]])[0] == 1
    assert set(reciprocal_rank_fusion([[1], [2]])) == {1, 2}
