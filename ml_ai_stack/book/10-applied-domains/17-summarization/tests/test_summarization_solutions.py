import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "solutions"))
from summarization_solutions import best_lambda, compression_ratio, luhn, novel_ngram_rate, query_focused
from summarization import evaluate, make_corpus, random_k


def test_luhn_beats_random():
    arts = make_corpus(100, seed=5)
    assert evaluate(luhn, arts)[0] > evaluate(random_k, arts)[0]


def test_best_lambda_in_grid():
    lam = best_lambda(make_corpus(40, seed=6))
    assert lam in (0.3, 0.5, 0.7, 0.8, 0.9, 1.0)


def test_query_focused_picks_matching_sentence():
    a = make_corpus(1, seed=7)[0]
    idx = query_focused(a["sentences"], "shares rose percent trading", 1)
    assert "shares" in a["sentences"][idx[0]]


def test_ratios():
    assert compression_ratio("a b", "a b c d") == 0.5
    assert novel_ngram_rate("a b c", "x a b c y") == 0.0
    assert novel_ngram_rate("c b a", "a b c") == 1.0
