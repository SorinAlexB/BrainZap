"""Tests for 6.18 steps 7-9: implicit feedback, BPR, two-stage ranking, beyond-accuracy metrics, online tests."""
import numpy as np

from recsys_pipeline import (BPR, PopularityModel, TwoStage, ab_test, click_probs, coverage, interleaving_test,
                             make_interactions, ranking_report, recommend_lists, retrieve, team_draft_interleave,
                             time_split, trending_counts)


def _small():
    d = make_interactions(n_users=300, n_items=200, seed=1)
    tr, te = time_split(d, 50)
    return d, tr, te, sorted(set(te.users.tolist()))


def test_interactions_have_no_repeats_and_respect_release_days():
    d = make_interactions(n_users=100, n_items=120, seed=0)
    pairs = set(zip(d.users.tolist(), d.items.tolist()))
    assert len(pairs) == len(d.users)
    assert np.all(d.days >= d.release[d.items])


def test_time_split_is_by_day():
    d, tr, te, _ = _small()
    assert tr.days.max() < 50 <= te.days.min()
    assert len(tr.users) + len(te.users) == len(d.users)


def test_bpr_loss_falls_and_beats_popularity():
    d, tr, te, users = _small()
    bpr = BPR(n_epochs=20, seed=0).fit(tr)
    assert bpr.loss_[-1] < bpr.loss_[0]
    pop = PopularityModel().fit(tr)
    assert ranking_report(recommend_lists(bpr, tr, users), te, tr)["ndcg"] > \
        ranking_report(recommend_lists(pop, tr, users), te, tr)["ndcg"]


def test_retrieval_excludes_seen_items_and_adds_trending():
    d, tr, te, users = _small()
    bpr = BPR(n_epochs=5, seed=0).fit(tr)
    seen = tr.seen()
    cand, scores = retrieve(bpr, users[0], seen[users[0]], 50, trending_counts(tr), 10)
    assert len(cand) == 60 and len(set(cand.tolist())) == 60
    assert not set(cand.tolist()) & set(seen[users[0]].tolist())


def test_two_stage_returns_unseen_top_k():
    d, tr, te, users = _small()
    ts = TwoStage(lambda: BPR(n_epochs=10, seed=0), n_candidates=50, n_trending=10).fit(tr)
    rec = ts.recommend(users[0], 10)
    assert len(rec) == 10 and not set(rec.tolist()) & set(tr.seen()[users[0]].tolist())


def test_coverage_of_identical_lists_is_small():
    lists = {u: np.arange(10) for u in range(50)}
    assert coverage(lists, 200) == 10 / 200


def test_team_draft_interleaving_takes_from_both_and_has_no_duplicates():
    r = np.random.default_rng(0)
    a, b = np.arange(10), np.arange(10)[::-1] + 5
    shown, team = team_draft_interleave(a, b, 10, r)
    assert len(shown) == 10 and len(set(shown.tolist())) == 10
    assert abs(int((team == 0).sum()) - int((team == 1).sum())) <= 1


def test_click_probabilities_fall_with_position():
    d, tr, te, users = _small()
    items = np.array([0, 0, 0, 0])
    d.release[0] = -1000
    p = click_probs(d, 0, items)
    assert np.all(np.diff(p) < 0)


def test_interleaving_detects_a_large_difference_and_ab_agrees_on_direction():
    d, tr, te, _ = _small()
    users = range(d.n_users)
    pop = recommend_lists(PopularityModel().fit(tr), tr, users)
    bpr = recommend_lists(BPR(n_epochs=20, seed=0).fit(tr), tr, users)
    share_b, p = interleaving_test(pop, bpr, d, 1500, day=50, seed=0)
    diff, p_ab = ab_test(pop, bpr, d, 1500, day=50, seed=0)
    assert share_b > 0.5 and p < 0.01 and diff > 0


def test_exercise5_penalty_raises_coverage():
    from recsys_solutions import popularity_penalty_tradeoff

    d, tr, te, users = _small()
    bpr = BPR(n_epochs=15, seed=0).fit(tr)
    res = popularity_penalty_tradeoff(bpr, tr, te, users, [0.0, 1.0])
    assert res[1][2] > res[0][2] and res[1][1] < res[0][1]
