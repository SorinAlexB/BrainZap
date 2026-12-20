import numpy as np
import pytest
import torch

from question_answering import (BM25, QAVocab, STOP, best_span, encode, evaluate, exact_match, f1_score,
                                make_people, make_squad, normalize_answer, open_domain_answer, passage_for,
                                predict, tokenize, train_reader)

PEOPLE = make_people(300, seed=0)


def test_examples_have_correct_spans():
    for e in make_squad(PEOPLE[:100], 3, unanswerable=0.3, seed=1):
        if e["answer"]:
            s, t = e["span"]
            assert " ".join(tokenize(e["context"])[s:t + 1]) == e["answer"]
        else:
            assert e["span"] is None


def test_unanswerable_passages_omit_the_fact():
    for e in make_squad(PEOPLE[:100], 3, unanswerable=1.0, distractors=0.0, seed=2):
        person = next(p for p in PEOPLE if p["name"] == e["name"])
        assert person[e["rel"]] not in tokenize(e["context"])


def test_squad_metrics():
    assert normalize_answer("The  Big, Apple!") == "big apple"
    assert exact_match("the Lyon", "lyon") == 1.0
    assert f1_score("city of lyon", "lyon") == pytest.approx(0.5)
    assert f1_score("", "") == 1.0 and f1_score("x", "") == 0.0


def test_best_span_respects_order_and_length():
    start = np.array([-9, -9, -9, 5.0, -9, -9])
    end = np.array([-9, -9, 9.0, -9, -9, 1.0])     # independent argmaxes: start 3, end 2
    (a, b), score = best_span(start, end, off=1, n=6, max_answer_len=3)
    assert a <= b < a + 3 and (a, b) == (3, 5) and score == 6.0


def test_encode_points_no_answer_at_cls():
    e = make_squad(PEOPLE[:5], 1, unanswerable=1.0, seed=3)[0]
    voc = QAVocab([e])
    ids, off, seg, s, t = encode(e, voc)
    assert s == t == 0 and seg[off] == 1 and seg[0] == 0


def test_bm25_ranks_the_right_biography_first():
    import random
    rng = random.Random(0)
    passages = [passage_for(p, rng) for p in PEOPLE]
    bm = BM25([tokenize(p) for p in passages])
    q = [t for t in tokenize(f"where was {PEOPLE[42]['name']} born ?") if t not in STOP]
    assert bm.top(q, 1) == [42]


def test_reader_learns():
    train = make_squad(PEOPLE[:250], 3, seed=4)
    test = make_squad(PEOPLE[250:], 2, seed=5)
    voc = QAVocab(train)
    model = train_reader(train, voc, epochs=6, lr=3e-3)
    assert evaluate(predict(model, voc, test), test)[0] > 0.5
