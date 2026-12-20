import numpy as np
import pytest

from summarization import (SupervisedExtractor, centroid, evaluate, fact_precision, lcs_length, lead, make_corpus,
                           map_reduce, mmr, oracle_labels, pagerank, redundancy, rouge_all, rouge_l, rouge_n,
                           textrank, tokens, unsupported_facts)

ARTS = make_corpus(120, seed=3)


def test_articles_have_lead_first_and_references():
    for a in ARTS[:20]:
        assert len(a["sentences"]) == 9 and len(a["reference"]) == 2
        assert a["facts"]["company"] in tokens(a["sentences"][0])


def test_rouge_definitions():
    assert rouge_n("a b c", "a b c")["f"] == 1.0
    r = rouge_n("the cat sat", "the cat sat on the mat", 1)
    assert r["p"] == 1.0 and r["r"] == pytest.approx(0.5)
    assert lcs_length("a b c d".split(), "a c d b".split()) == 3
    assert rouge_l("police killed the gunman", "police kill the gunman")["f"] == pytest.approx(0.75)
    assert rouge_all("x y", "a b") == (0.0, 0.0, 0.0)


def test_pagerank_sums_to_one_and_prefers_hubs():
    W = np.array([[0, 1, 1, 1], [1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0.0]])
    r = pagerank(W)
    assert r.sum() == pytest.approx(1) and r.argmax() == 0


def test_extractors_return_k_distinct_indices():
    s = ARTS[0]["sentences"]
    for f in (lead, centroid, textrank, mmr):
        idx = f(s, 3)
        assert len(set(idx)) == 3 and all(0 <= i < len(s) for i in idx)


def test_mmr_reduces_redundancy_and_lead_beats_random_order():
    red_c = np.mean([redundancy(a["sentences"], centroid(a["sentences"], 2)) for a in ARTS])
    red_m = np.mean([redundancy(a["sentences"], mmr(a["sentences"], 2)) for a in ARTS])
    assert red_m < red_c
    assert evaluate(lead, ARTS)[1] > evaluate(lead, make_corpus(120, seed=3, shuffle=True))[1]


def test_supervised_and_oracle():
    sup = SupervisedExtractor().fit(ARTS[:80])
    o = np.mean([rouge_all(" ".join(a["sentences"][i] for i in sorted(oracle_labels(a))), " ".join(a["reference"]))[0]
                 for a in ARTS[80:]])
    s = evaluate(sup, ARTS[80:])[0]
    assert s > evaluate(centroid, ARTS[80:])[0] and s <= o + 1e-9


def test_fact_check_and_map_reduce():
    a = ARTS[0]
    src = " ".join(a["sentences"])
    assert unsupported_facts(" ".join(a["reference"]), src) == set()
    assert "9999" in unsupported_facts("it cost 9999 euros", src)
    assert fact_precision("no facts here", src) == 1.0
    long = ARTS[0]["sentences"] + ARTS[1]["sentences"]
    idx = map_reduce(long, 4, chunk=9, per_chunk=2)
    assert len(idx) == 4 and any(i < 9 for i in idx) and any(i >= 9 for i in idx)
