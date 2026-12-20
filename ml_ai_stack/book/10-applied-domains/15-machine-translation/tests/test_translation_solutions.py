import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "solutions"))
from translation_solutions import (brevity_penalty, paired_bootstrap, sentence_bleu_smoothed, symmetric_alignment,
                                   tag_synthetic)
from translation import align_model1, corpus_bleu, ibm_model1, make_corpus


def test_brevity_penalty():
    assert brevity_penalty(10, 8) == 1.0
    assert brevity_penalty(5, 10) == pytest.approx(0.36788, abs=1e-5)


def test_smoothed_sentence_bleu():
    r = "lo cano vecchio una gata vedet".split()
    h = "vedet una gata lo cano vecchio".split()
    assert corpus_bleu([h], [r]) == 0.0
    assert sentence_bleu_smoothed(h, r) > 20
    assert sentence_bleu_smoothed(r, r) == pytest.approx(100)


def test_paired_bootstrap():
    refs = [["a", "b", "c", "d", "e"]] * 30
    good = [["a", "b", "c", "d", "e"]] * 30
    bad = [["a", "b", "x", "d", "e"]] * 30
    assert paired_bootstrap(good, bad, refs, n=200) == 1.0
    assert paired_bootstrap(bad, good, refs, n=200) == 0.0


def test_tag_synthetic():
    assert tag_synthetic([(["a", "b"], ["c"])]) == [(["<bt>", "a", "b"], ["c"])]


def test_symmetric_alignment_is_more_precise():
    corpus = make_corpus(1200, seed=5)
    pairs = [(s, t) for s, t, _ in corpus[:1000]]
    t_ef = ibm_model1(pairs, 8)
    t_fe = ibm_model1([(t, s) for s, t in pairs], 8)
    one = both = one_ok = both_ok = 0
    for s, t, gold in corpus[1000:1100]:
        g = {(i, j) for j, i in enumerate(gold)}
        d1 = {(i, j) for j, i in enumerate(align_model1(t_ef, s, t)) if i >= 0}
        d2 = symmetric_alignment(t_ef, t_fe, s, t)
        one += len(d1); one_ok += len(d1 & g)
        both += len(d2); both_ok += len(d2 & g)
    assert both_ok / both > one_ok / one
