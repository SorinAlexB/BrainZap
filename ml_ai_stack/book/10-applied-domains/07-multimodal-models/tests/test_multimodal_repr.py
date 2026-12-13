import numpy as np
import torch

import multimodal_repr as mr

torch.set_num_threads(1)


def test_make_reviews_deterministic_and_leak_rates():
    a, b = mr.make_reviews(500, 3), mr.make_reviews(500, 3)
    assert a[0] == b[0] and (a[1] == b[1]).all()
    lists, price, tags, y = mr.make_reviews(4000, 0)
    has = np.array([mr.SPURIOUS in t for t in lists])
    assert has[y == 1].mean() > 0.85 and has[y == 0].mean() < 0.15
    clean = mr.make_reviews(4000, 0, leak=0.5)
    has_c = np.array([mr.SPURIOUS in t for t in clean[0]])
    assert abs(has_c[clean[2] == 1].mean() - has_c[clean[2] == 0].mean()) < 0.05


def test_text_stats_and_buckets():
    assert mr.text_stats([[1, 1, 2], [], [4, mr.ENDQ]], [2.0, 0.0, 1.0]).tolist() == [[3.0, 2.0, 0.0, 2.0], [0.0, 0.0, 0.0, 0.0], [2.0, 2.0, 1.0, 1.0]]
    edges = mr.bucket_edges(np.arange(100.0))
    assert len(edges) == mr.N_BUCKETS - 1
    assert np.searchsorted(edges, [0.0, 99.0]).tolist() == [0, mr.N_BUCKETS - 1]


def test_permute_token_keeps_count_and_changes_rows():
    lists = [[1, 5], [2], [5, 3], [4]]
    out = mr.permute_token(lists, 5, seed=1)
    assert sum(5 in t for t in out) == 2
    assert all(sorted(x for x in a if x != 5) == sorted(x for x in b if x != 5) for a, b in zip(lists, out))


def test_net_forward_shapes_for_every_view():
    lists, price, tags, y = mr.make_reviews(40, 0)
    net, enc = mr.fit_review_model((lists, price, tags, y), ("bow", "bag", "stats", "price", "price_num"), epochs=2)
    out = net(*enc(lists, price, tags))
    assert out.shape == (40,)


def test_buckets_beat_a_number_for_a_peaked_effect():
    tr, va = mr.make_reviews(2500, 0), mr.make_reviews(1000, 1)
    num = mr.fit_review_model(tr, ("price_num",))
    bkt = mr.fit_review_model(tr, ("price",))
    assert mr.accuracy(*bkt, va) > mr.accuracy(*num, va) + 0.05


def test_importance_finds_the_planted_token():
    tr, va = mr.make_reviews(2500, 0), mr.make_reviews(1000, 1)
    net, enc = mr.fit_review_model(tr, ("bow", "price"))
    imp = mr.token_importance(net, enc, va, range(mr.VOCAB))
    assert max(imp, key=imp.get) == mr.SPURIOUS and imp[mr.SPURIOUS] > 0.1
    clean = mr.make_reviews(1000, 2, leak=0.5)
    assert mr.accuracy(net, enc, clean) < mr.accuracy(net, enc, va) - 0.1


def test_permute_group_moves_the_pair_together():
    from multimodal_solutions import permute_group
    lists = [[7, 8, 1], [2], [7, 8], [3], [4, 5]]
    out = permute_group(lists, [7, 8], seed=0)
    assert sum(7 in t for t in out) == sum(8 in t for t in out) == 2
    assert all((7 in t) == (8 in t) for t in out)
    assert [sorted(x for x in t if x not in (7, 8)) for t in out] == [sorted(x for x in t if x not in (7, 8)) for t in lists]


def test_full_model_beats_best_single_view_on_clean_data_and_planted_token_dominates():
    tr, va = mr.make_reviews(3000, 0), mr.make_reviews(1000, 1)
    clean = mr.make_reviews(1000, 2, leak=0.5)
    single = {u: mr.accuracy(*mr.fit_review_model(tr, u), clean) for u in [("bow",), ("bag",), ("stats",), ("price",)]}
    full = mr.fit_review_model(tr, ("bow", "stats", "price"))
    assert mr.accuracy(*full, clean) > max(single.values()) + 0.02
    imp = mr.token_importance(*full, va, range(mr.VOCAB))
    ranked = sorted(imp.values(), reverse=True)
    assert max(imp, key=imp.get) == mr.SPURIOUS and ranked[0] > 5 * ranked[1]


def test_negation_task_linear_bag_fails_bigram_works():
    from sklearn.linear_model import LogisticRegression
    tr, y = mr.make_negation_task(2000, 0)
    te, yte = mr.make_negation_task(800, 1)
    lin = LogisticRegression(max_iter=2000).fit(mr.unigram_features(tr), y)
    big = LogisticRegression(max_iter=2000).fit(mr.bigram_features(tr), y)
    assert lin.score(mr.unigram_features(te), yte) < 0.65 and big.score(mr.bigram_features(te), yte) > 0.99
    assert all(sum(t in (mr.GOOD, mr.BAD) for t in r) == 1 for r in tr)
