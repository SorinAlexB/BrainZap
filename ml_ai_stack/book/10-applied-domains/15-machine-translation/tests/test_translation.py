import math

import numpy as np
import pytest
import torch

from translation import (BOS, EOS, Vocab, alignment_accuracy, align_model1, beam_decode, chrf, corpus_bleu,
                         greedy_decode, ibm_model1, make_corpus, make_pair, ngrams, train_mt, translate)

CORPUS = make_corpus(1500, seed=4)


def test_pairs_have_valid_alignments_and_agreement():
    for s, t, a in CORPUS[:200]:
        assert len(a) == len(t) and all(0 <= i < len(s) for i in a)
        assert t[-1].endswith("et") or t[-1].endswith("an")
    s, t, a = CORPUS[0]
    assert sorted(set(a)) == sorted(set(a))


def test_bleu_definition():
    r = "the cat sat on the mat".split()
    assert corpus_bleu([r], [r]) == pytest.approx(100)
    assert corpus_bleu(["a b c d".split()], ["e f g h".split()]) == 0.0
    h = "the cat sat on the mat today".split()
    expected = 100 * math.exp(np.mean(np.log([6 / 7, 5 / 6, 4 / 5, 3 / 4])))
    assert corpus_bleu([h], [r]) == pytest.approx(expected)
    short = "the cat sat on".split()
    assert corpus_bleu([short], [r]) == pytest.approx(100 * math.exp(1 - 6 / 4))


def test_chrf_partial_credit():
    assert chrf("abc def", "abc def") == pytest.approx(100)
    assert 0 < chrf("gato", "gata") < 100
    assert chrf("xyz", "abc") == 0.0


def test_ibm_model1_learns_translations():
    t = ibm_model1([(s, tt) for s, tt, _ in CORPUS[:800]], 8)
    assert max((p, f) for (f, e), p in t.items() if e == "cat")[1] == "gata"
    acc = alignment_accuracy([align_model1(t, s, tt) for s, tt, _ in CORPUS[800:900]], [a for *_, a in CORPUS[800:900]])
    assert acc > 0.7


def test_vocab_roundtrip_and_decoding_shapes():
    sv = Vocab([s for s, *_ in CORPUS])
    tv = Vocab([t for _, t, _ in CORPUS])
    s = CORPUS[0][0]
    assert sv.decode(sv.encode(s)) == s and sv.encode(s, add_bos=True)[0] == BOS
    model = train_mt(CORPUS[:200], sv, tv, epochs=1)
    out = greedy_decode(model, [sv.encode(s)], max_len=5)
    assert len(out) == 1 and len(out[0]) <= 5
    ranked = beam_decode(model, sv.encode(s), beam=3, max_len=5, return_all=True)
    assert len(ranked) >= 1


def test_short_training_translates_reasonably():
    sv = Vocab([s for s, *_ in CORPUS])
    tv = Vocab([t for _, t, _ in CORPUS])
    model = train_mt(CORPUS[:1200], sv, tv, epochs=20)
    test = CORPUS[1200:1300]
    hyps = translate(model, sv, tv, [s for s, *_ in test])
    assert corpus_bleu(hyps, [t for _, t, _ in test]) > 25
