import random
from collections import Counter

import pytest

from info_extraction import (RELATIONS, RelationClassifier, TripleStore, distant_labels, link_context, link_prediction,
                             link_prior, make_sentences, make_world, pattern_extract, popularity_baseline, prf,
                             surface, train_transe)

W = make_world()


def test_world_is_consistent():
    assert len(W["kb"]) == 710
    assert all(r in RELATIONS for _, r, _ in W["kb"])
    assert any(len(v) > 1 for v in W["aliases"].values())
    for h, r, t in W["kb"]:
        if r == "works_for":
            assert W["types"][h] == "PER" and W["types"][t] == "ORG"


def test_relation_sentences_express_kb_triples():
    for s in make_sentences(W, 200, seed=3):
        assert surface(W, s["head"]) in s["text"] and surface(W, s["tail"]) in s["text"]
        if s["relation"]:
            assert (s["head"], s["relation"], s["tail"]) in W["kb"]


def test_prf():
    assert prf(["a", None, "b"], ["a", "b", None]) == (0.5, 0.5, 0.5)
    assert prf([None, None], [None, None])[2] == 0.0


def test_patterns_precise_but_incomplete():
    s = make_sentences(W, 600, seed=4)
    p, r, _ = prf([pattern_extract(x) for x in s], [x["relation"] for x in s])
    assert p > 0.95 and r < 0.5


def test_classifier_beats_patterns_and_distant_labels_are_noisy():
    tr, te = make_sentences(W, 1200, seed=5), make_sentences(W, 500, seed=6)
    gold = [x["relation"] for x in te]
    f_clf = prf(RelationClassifier().fit(W, tr).predict(te), gold)[2]
    f_pat = prf([pattern_extract(x) for x in te], gold)[2]
    assert f_clf > f_pat + 0.3
    noise = sum(d != x["relation"] for d, x in zip(distant_labels(W, tr), tr)) / len(tr)
    assert 0.05 < noise < 0.25


def test_context_improves_linking():
    tr, te = make_sentences(W, 1500, seed=7), make_sentences(W, 800, seed=8)
    counts = Counter(e for s in tr for e in (s["head"], s["tail"]))
    amb = [(s[k + "_text"], s["text"], s[k]) for s in te for k in ("head", "tail")
           if len(W["aliases"].get(s[k + "_text"], [])) > 1]
    prior = sum(link_prior(W, m, counts) == g for m, _, g in amb)
    ctx = sum(link_context(W, m, t, counts) == g for m, t, g in amb)
    assert ctx > prior


def test_triple_store_query_and_rules():
    st = TripleStore([("a", "p", "b"), ("b", "p", "c"), ("a", "q", "x")])
    assert st.query([("?s", "p", "?o"), ("?o", "p", "?z")]) == [{"?s": "a", "?o": "b", "?z": "c"}]
    added = st.infer([([("?x", "p", "?y"), ("?y", "p", "?z")], ("?x", "p", "?z"))])
    assert added == 1 and ("a", "p", "c") in st.triples
    assert st.query([("nobody", "p", "?o")]) == []


def test_transe_beats_popularity():
    ents = sorted(W["types"])
    eid = {e: i for i, e in enumerate(ents)}
    rid = {r: i for i, r in enumerate(RELATIONS)}
    T = [(eid[h], rid[r], eid[t]) for h, r, t in sorted(W["kb"])]
    random.Random(1).shuffle(T)
    held = [t for t in T if t[1] == rid["works_for"]][:40]
    kept = [t for t in T if t not in set(held)]
    m = train_transe(kept, len(ents), len(RELATIONS), dim=32, epochs=60)
    assert link_prediction(m, held, T, len(ents))[0] > popularity_baseline(kept, held, T, len(ents))[0] + 0.15
