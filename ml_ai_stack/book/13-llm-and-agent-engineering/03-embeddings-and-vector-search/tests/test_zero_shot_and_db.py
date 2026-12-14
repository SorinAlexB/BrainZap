import numpy as np

from vector_db_filter import (DOMAIN2_WORDS, FilteredIVF, make_docs_and_queries, topic_precision)
from vector_search import (TOPIC_WORDS, CooccurrenceEmbedder, IVFIndex, l2_normalize, make_clustered_data,
                           make_training_corpus)
from zero_shot_embed import (TOPIC_ORDER, confusion_matrix, make_labelled_docs, zero_shot_predict,
                             zero_shot_predict_loop)

EMB = CooccurrenceEmbedder(dim=16).fit(make_training_corpus(400, seed=0))


def test_vectorised_zero_shot_equals_loop():
    texts, y = make_labelled_docs(60, seed=1)
    D = EMB.transform(texts)
    L = EMB.transform(["planet star space telescope", "kitchen recipe bake cake", "football match goal team", "python code program function"])
    assert np.array_equal(zero_shot_predict(D, L), zero_shot_predict_loop(D, L))


def test_zero_shot_beats_chance_with_good_labels_and_is_chance_with_unknown_names():
    texts, y = make_labelled_docs(300, seed=11)
    D = EMB.transform(texts)
    good = EMB.transform(["planet star space telescope", "kitchen recipe bake cake", "football match goal team",
                          "python code program function"])
    assert (zero_shot_predict(D, good) == y).mean() > 0.85
    names = EMB.transform(TOPIC_ORDER)                 # the topic names are not in the embedder's vocabulary
    assert np.allclose(names, 0)
    assert (zero_shot_predict(D, names) == y).mean() < 0.35


def test_confusion_matrix_counts():
    y = np.array([0, 0, 1, 2, 2, 2])
    pred = np.array([0, 1, 1, 2, 2, 0])
    m = confusion_matrix(y, pred, 3)
    assert m.sum() == 6 and m.trace() == 4 and m[0, 1] == 1 and m[2, 0] == 1


def _db(n=3000, nlist=32, n_meta=40):
    base = make_clustered_data(n=n, dim=32, n_clusters=30, noise=1.6, seed=0)
    meta = np.random.default_rng(1).integers(0, n_meta, size=n)
    return FilteredIVF(IVFIndex(nlist=nlist, seed=0).build(base), meta), base, meta


def test_post_filter_can_return_fewer_than_k_but_never_more():
    db, base, meta = _db()
    q = base[5]
    sizes = [len(db.search_post_filter(base[i], 10, 4, wanted=3)) for i in range(40)]
    assert max(sizes) <= 10 and min(sizes) < 10


def test_pre_filter_returns_k_when_enough_items_match():
    db, base, meta = _db()
    wanted = 3
    assert (meta == wanted).sum() >= 10
    for i in range(20):
        ids, probed = db.search_pre_filter(base[i], 10, 2, wanted)
        assert len(ids) == 10 and all(meta[j] == wanted for j in ids) and probed >= 2


def test_upsert_is_searchable_and_delete_hides_without_rebuild():
    db, base, meta = _db()
    v = l2_normalize(np.random.default_rng(5).normal(size=(1, 32)))[0]
    new = db.upsert(v, meta=999)
    ids, _ = db.search_pre_filter(v, 1, 4, 999)
    assert ids.tolist() == [new]
    db.delete(new)
    ids, _ = db.search_pre_filter(v, 1, 32, 999)
    assert len(ids) == 0


def test_domain_shift_drops_topic_precision_and_adaptation_restores_it():
    d2, q2, l2 = make_docs_and_queries(DOMAIN2_WORDS, 150, seed=2)
    d1, q1, l1 = make_docs_and_queries(TOPIC_WORDS, 150, seed=1)
    in_domain = topic_precision(EMB.transform, d1, q1, l1)
    shifted = topic_precision(EMB.transform, d2, q2, l2)
    rng = np.random.default_rng(9)
    extra = []
    for _ in range(300):
        words = list(rng.choice(DOMAIN2_WORDS[sorted(DOMAIN2_WORDS)[int(rng.integers(3))]], size=6, replace=False))
        extra.append(" ".join(words + ["the", "a"]))
    adapted = CooccurrenceEmbedder(dim=16).fit(make_training_corpus(400, seed=0) + extra)
    assert in_domain > 0.95 and shifted < 0.45
    assert topic_precision(adapted.transform, d2, q2, l2) > 0.95
