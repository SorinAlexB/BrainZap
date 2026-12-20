import sys
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "solutions"))
from info_extraction_solutions import (at_least_one, bootstrap_patterns, distmult_score, per_relation_f1,
                                       rule_link_predictor)
from info_extraction import RelationClassifier, TransE, TripleStore, make_sentences, make_world

W = make_world()


def test_bootstrap_finds_more_than_one_phrase():
    sents = make_sentences(W, 1500, seed=9)
    seeds = {"born_in": [(h, t) for h, r, t in sorted(W["kb"]) if r == "born_in"][:20]}
    phrases = bootstrap_patterns(sents, seeds)
    assert "was born in" in phrases["born_in"]


def test_per_relation_f1():
    f = per_relation_f1(["a", "a", "b"], ["a", "b", "b"])
    assert abs(f["a"] - 2 / 3) < 1e-9 and abs(f["b"] - 2 / 3) < 1e-9


def test_at_least_one():
    sents = make_sentences(W, 300, seed=10)
    clf = RelationClassifier().fit(W, sents)
    out = at_least_one(W, sents, clf.predict)
    s = next(x for x in sents if x["relation"])
    assert s["relation"] in out[(s["head"], s["tail"])]


def test_rule_link_predictor():
    st = TripleStore(W["kb"])
    p = next(h for h, r, t in sorted(W["kb"]) if r == "born_in")
    preds = rule_link_predictor(st, p)
    city = next(t for h, r, t in W["kb"] if h == p and r == "born_in")
    assert all((o, "headquartered_in", city) in W["kb"] for o in preds)


def test_distmult_is_symmetric():
    m = TransE(5, 2, 8)
    h, r, t = torch.tensor([1]), torch.tensor([0]), torch.tensor([3])
    assert torch.allclose(distmult_score(m, h, r, t), distmult_score(m, t, r, h))
