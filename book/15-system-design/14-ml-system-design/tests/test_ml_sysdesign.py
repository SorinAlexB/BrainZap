import math

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from ml_sysdesign import (alert_budget_metrics, average_precision, best_cost_threshold, capacity_plan,
                          count_in_past, count_so_far_today, count_whole_day, embedding_table_bytes,
                          feature_parity, funnel_recall, make_catalogue, make_transactions,
                          observed_positive_rate, prediction_workload, simulate_feedback_loop,
                          top_k_indices, two_stage, window_positive_rate)
from mlsysdesign_solutions import (expected_cost_threshold, exploration_share_needed, parity_report,
                                   servers_for_peak, two_stage_cost_ratio, window_needed)


@pytest.fixture(scope="module")
def small():
    return make_transactions(n_cards=300, days=3, seed=1)


def test_transactions_sorted_labelled_and_deterministic(small):
    assert small.t.is_monotonic_increasing
    assert set(small.is_fraud.unique()) == {0, 1}
    again = make_transactions(n_cards=300, days=3, seed=1)
    assert small.equals(again)


def test_count_in_past_matches_brute_force(small):
    got = count_in_past(small, 10)
    t, card = small.t.to_numpy(), small.card.to_numpy()
    for i in range(0, len(small), 37):
        expect = np.sum((card == card[i]) & (t < t[i]) & (t >= t[i] - 10))
        assert got[i] == expect


def test_online_count_never_exceeds_whole_day_and_last_row_agrees(small):
    online, whole = count_so_far_today(small), count_whole_day(small)
    assert (online <= whole).all()
    last = small.groupby(["card", "day"]).tail(1).index
    assert (online[last] == whole[last]).all()
    assert feature_parity(whole, online) > 0.3
    assert feature_parity(online, online) == 0.0


def test_average_precision_matches_sklearn():
    rng = np.random.default_rng(0)
    y = (rng.random(500) < 0.1).astype(int)
    s = rng.random(500) + 0.5 * y
    assert average_precision(y, s) == pytest.approx(average_precision_score(y, s), abs=1e-9)
    assert average_precision(np.zeros(5), np.arange(5)) == 0.0


def test_alert_budget_counts():
    y = np.array([1, 0, 1, 0, 0, 1])
    s = np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1])
    m = alert_budget_metrics(y, s, 3)
    assert m["caught"] == 2 and m["precision"] == pytest.approx(2 / 3) and m["recall"] == pytest.approx(2 / 3)


def test_best_cost_threshold_is_near_theory_for_calibrated_scores():
    rng = np.random.default_rng(0)
    p = rng.random(60000) ** 3
    y = (rng.random(60000) < p).astype(int)
    t = best_cost_threshold(y, p, 5, 200)
    assert t == pytest.approx(5 / 205, abs=0.01)


def test_label_delay_closed_form_matches_simulation():
    rng = np.random.default_rng(0)
    ages = rng.uniform(0, 7, 300_000)
    delay = rng.exponential(10.0, 300_000)
    sim = np.mean(delay < ages)
    assert sim == pytest.approx(window_positive_rate(1.0, 10.0, 7), abs=0.003)
    assert observed_positive_rate(1.0, 10.0, 0) == 0.0
    assert observed_positive_rate(0.01, 10.0, 1e6) == pytest.approx(0.01)


def test_top_k_and_two_stage_with_all_candidates_is_exact():
    users, items, q, f = make_catalogue(n_items=500, n_users=3, dim=8, seed=2)
    s = np.array([5.0, 1.0, 9.0, 3.0])
    assert top_k_indices(s, 2).tolist() == [2, 0]
    assert top_k_indices(s, 10).tolist() == [2, 0, 3, 1]
    got, n = two_stage(users[0], items, q, f, 500, 10)
    assert n == 500 and funnel_recall(users, items, q, f, 500) == 1.0


def test_funnel_recall_increases_with_candidates():
    users, items, q, f = make_catalogue(n_items=2000, n_users=20, dim=8, seed=3)
    r = [funnel_recall(users, items, q, f, n) for n in (20, 100, 500)]
    assert r[0] < r[1] < r[2] <= 1.0


def test_exploration_helps_in_feedback_loop():
    ctr = np.full(120, 0.03)
    ctr[80:83] = 0.15
    none = np.mean([simulate_feedback_loop(ctr, 80, 600, 5, 0.0, seed=s)["items_ever_shown"] for s in range(5)])
    some = np.mean([simulate_feedback_loop(ctr, 80, 600, 5, 0.3, seed=s)["items_ever_shown"] for s in range(5)])
    assert none == 80 and some > 110


def test_prediction_workload_and_capacity():
    w = prediction_workload(10e6, 0.2, 5, 1)
    assert w["batch_wasted_fraction"] == pytest.approx(0.8) and w["online_predictions"] == 10e6
    assert prediction_workload(10e6, 0.2, 5, 2)["batch_max_staleness_h"] == 12
    plan = capacity_plan(10e6, 3, 0.04, 8, 0.5)
    assert plan["avg_qps"] == pytest.approx(10e6 / 86400)
    assert plan["in_flight"] == pytest.approx(plan["peak_qps"] * 0.04)
    assert plan["servers"] == 4
    assert embedding_table_bytes(100e6, 64) == 25.6e9


def test_solutions():
    assert expected_cost_threshold(5, 200) == pytest.approx(5 / 205)
    w = window_needed(0.01, 10, 0.9)
    assert window_positive_rate(0.01, 10, w) / 0.01 == pytest.approx(0.9, abs=1e-6)
    assert servers_for_peak(50e6, 4, 0.025, 4, 0.5) == 29
    assert two_stage_cost_ratio(20000, 1000) == pytest.approx(0.07)
    eps = exploration_share_needed(100, 1000, 5)
    assert 1 - (1 - eps / 100) ** 5000 == pytest.approx(0.95)
    r = parity_report(np.array([1, 2, 3.0]), np.array([1, 5, 3.0]))
    assert r["share_different"] == pytest.approx(1 / 3) and r["max_abs_diff"] == 3.0


# ------------------------------------------------------------------ diversity re-ranking (Step 6b)

def test_mmr_with_lambda_zero_is_plain_top_k():
    from ml_sysdesign import make_topic_feed, mmr_rerank, top_k_indices
    users, items, _ = make_topic_feed(n_items=500, n_users=5, seed=1)
    for u in users:
        rel = items @ u
        assert mmr_rerank(rel, items, 10, 0.0) == top_k_indices(rel, 10).tolist()


def test_mmr_penalises_near_duplicates_and_validates():
    from ml_sysdesign import mmr_rerank
    vecs = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    rel = np.array([0.9, 0.89, 0.5])
    assert mmr_rerank(rel, vecs, 2, 0.0) == [0, 1]
    assert mmr_rerank(rel, vecs, 2, 0.6) == [0, 2]            # the duplicate of item 0 is pushed down
    assert len(mmr_rerank(rel, vecs, 10, 0.5)) == 3 and len(set(mmr_rerank(rel, vecs, 3, 0.5))) == 3
    with pytest.raises(ValueError):
        mmr_rerank(rel, vecs, 2, 1.5)


def test_topic_entropy_values():
    from ml_sysdesign import topic_entropy
    assert topic_entropy(np.array([3, 3, 3])) == 0.0
    assert topic_entropy(np.array([0, 1, 2, 3])) == pytest.approx(np.log(4))


def test_diversity_never_decreases_with_lambda_and_clicks_do_not_rise():
    from ml_sysdesign import feed_tradeoff, make_topic_feed
    users, items, topic = make_topic_feed(n_items=1500, n_users=80, seed=0)
    rows = [feed_tradeoff(users, items, topic, lam) for lam in (0.0, 0.2, 0.4, 0.6, 1.0)]
    ent = [r["entropy"] for r in rows]
    assert all(b >= a - 1e-9 for a, b in zip(ent, ent[1:])) and ent[-1] > ent[0] + 0.3
    three = [r["three_topics"] for r in rows]
    assert all(b >= a - 1e-9 for a, b in zip(three, three[1:]))
    clicks = [r["clicks"] for r in rows]
    assert all(b <= a + 1e-9 for a, b in zip(clicks, clicks[1:]))
