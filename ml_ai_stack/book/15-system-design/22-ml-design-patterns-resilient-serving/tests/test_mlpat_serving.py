import math

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from mlpat_contract import Contract, breaking_changes, deployment_for
from mlpat_continued_eval import (decay_curve, first_alarm, log_labels, log_predictions, make_drifting_data, open_log,
                                  retrain_interval, simulate_intervention, weekly_accuracy)
from mlpat_keyed import (KeyedModel, RequestKey, accuracy_by_segment, join_by_key, join_positionally, merge_top_k,
                         results_for_client, run_merged_batch, score_shards_out_of_order, shard_top_k)
from mlpat_serving import LocalEndpoint, ServedModel, UnknownSignature, make_ticket_data
from mlpat_serving_solutions import (classify_change, expected_fixed_points, expected_observed_rate, false_alarm_probability,
                                     global_top_k_from_shards, positional_join_ok_probability, two_phase_cost, weekly_noise)
from mlpat_twophase import OfflineQueue, TwoPhase, estimate_gate_recall_from_sample, make_events


@pytest.fixture(scope="module")
def served():
    x, y = make_ticket_data(2000, 0)
    return ServedModel(x, y), x, y


def test_signatures_outputs_and_unknown_raises(served):
    m, x, _ = served
    d = m.serve("default", x[:4])
    assert set(d) == {"probability", "class"} and np.all((d["probability"] > 0) & (d["probability"] < 1))
    assert d["class"] == [m.CLASS_NAMES[int(p >= 0.5)] for p in d["probability"]]
    assert np.allclose(1 / (1 + np.exp(-m.serve("logits", x[:4])["logits"])), np.clip(d["probability"], 1e-4, 1 - 1e-4))
    assert m.serve("explain", x[:1])["attribution"].shape == (1, 5) and set(m.serve("explain", x[:1])) == {"attribution", "baseline"}
    with pytest.raises(UnknownSignature):
        m.serve("nope", x[:1])


def test_explain_is_costlier_and_efficient(served):
    import time
    m, x, _ = served
    t0 = time.perf_counter(); m.serve("default", x[:1]); a = time.perf_counter() - t0
    t0 = time.perf_counter(); m.serve("explain", x[:1]); b = time.perf_counter() - t0
    assert b > 10 * a
    out = m._explain(x[3:4], n_perm=20)
    assert out["attribution"][0].sum() == pytest.approx(m.pipe.predict_proba(x[3:4])[0, 1] - out["baseline"][0], abs=1e-9)
    full = m._explain(x[3:4], n_perm=len(m.background))                      # every background row: no sampling error
    assert full["baseline"][0] == pytest.approx(m.pipe.predict_proba(m.background)[:, 1].mean())


def test_http_endpoint_matches_in_process(served):
    m, x, _ = served
    ep = LocalEndpoint(m).start()
    try:
        assert np.allclose(ep.call("logits", x[:3])["logits"], m.serve("logits", x[:3])["logits"])
        assert ep.call("default", x[:2])["class"] == m.serve("default", x[:2])["class"]
    finally:
        ep.stop()


def test_positional_join_wrong_and_keyed_join_right(served):
    _, x, y = served
    clf = LogisticRegression().fit(x, y)
    keys = [f"k{i}" for i in range(800)]
    truth = clf.predict_proba(x[:800])[:, 1]
    arrived = score_shards_out_of_order(lambda a: clf.predict_proba(a)[:, 1], x[:800], keys, 8, seed=3)
    assert np.allclose(join_by_key(arrived, keys), truth)
    assert np.mean(np.isclose(join_positionally([s for _, s in arrived]), truth)) < 0.6
    assert positional_join_ok_probability(8) == pytest.approx(1 / 40320)


def test_top_k_merge_equals_global_sort():
    rng = np.random.default_rng(0)
    scores = rng.random(1000)
    keys = [f"k{i}" for i in range(1000)]
    shards = [shard_top_k(keys[i::7], scores[i::7], 10) for i in range(7)]
    expect = sorted(zip(scores.tolist(), keys), reverse=True)[:10]
    assert merge_top_k(shards, 10) == expect
    whole = [list(zip(scores[i::7].tolist(), keys[i::7])) for i in range(7)]
    assert global_top_k_from_shards(whole, 10) == expect


def test_keyed_wrapper_and_merged_batch_routing(served):
    _, x, y = served
    clf = LogisticRegression().fit(x, y)
    km = KeyedModel(clf)
    assert np.array_equal(km.predict(x[:5]), clf.predict(x[:5]))
    assert km.predict_keyed(["a", "b"], x[:2]) == dict(zip(["a", "b"], clf.predict(x[:2]).tolist()))
    with pytest.raises(ValueError):
        km.predict_keyed(["a"], x[:2])
    res = run_merged_batch(clf.predict, [("app", 1, "m", x[:3]), ("web", 2, "d", x[3:5]), ("app", 3, "m", x[5:6])])
    assert len(results_for_client(res, "app")) == 4 and len(results_for_client(res, "web")) == 2
    assert res[RequestKey("web", 2, 1, "d")] == int(clf.predict(x[4:5])[0])
    truth = {k: v for k, v in res.items()}
    assert accuracy_by_segment(res, truth) == {"d": 1.0, "m": 1.0}


def test_prediction_log_joins_late_labels_and_trigger_fires_in_expected_week():
    con = open_log()
    n_weeks, per_day = 12, 200
    ids = np.arange(n_weeks * 7 * per_day)
    days = np.repeat(np.arange(n_weeks * 7), per_day)
    rng = np.random.default_rng(0)
    # accuracy 0.9 for weeks 0-5, 0.7 after: probabilities that are right with those chances
    truth = rng.integers(0, 2, len(ids))
    right = rng.random(len(ids)) < np.where(days // 7 < 6, 0.9, 0.7)
    prob = np.where(right == (truth == 1), 0.9, 0.1)
    log_predictions(con, ids, "v1", days, prob)
    arrived = days < 10 * 7                                              # the last two weeks have no labels yet
    log_labels(con, ids[arrived], truth[arrived])
    table = weekly_accuracy(con)
    assert [w for _, w, _, _ in table] == list(range(10)) and all(n == 7 * per_day // 7 * 1 or n == 1400 for _, _, n, _ in table)
    acc = np.array([a for *_, a in table])
    assert first_alarm(acc, 0.9, 0.05) == 6


def test_first_alarm_none_and_retrain_interval():
    assert first_alarm(np.array([0.9, 0.89, 0.91]), 0.9, 0.05) is None
    assert retrain_interval(np.array([0.9, 0.88, 0.84, 0.8]), 0.05) == 2
    assert retrain_interval(np.array([0.9, 0.89]), 0.05) is None


def test_decay_is_monotone_and_trigger_noise_formula():
    curve = decay_curve()
    assert curve[-1] < curve[0] - 0.1 and np.all(np.diff(curve) < 0.01)
    assert weekly_noise(0.9, 300) == pytest.approx(math.sqrt(0.09 / 300))
    assert false_alarm_probability(0.02, 0.9, 300) > 0.9 > 0.3 > false_alarm_probability(0.06, 0.9, 300)


def test_control_group_recovers_untreated_rate():
    sim = simulate_intervention(n=120_000, holdout=0.1, discount_effect=0.6, seed=0)
    assert abs(sim["observed_in_control"] - sim["untreated_truth"]) < 0.02
    assert sim["observed_among_flagged"] < 0.6 * sim["untreated_truth"]
    assert expected_observed_rate(0.64, 0.6, 0.1) == pytest.approx(0.9 * 0.4 * 0.64 + 0.1 * 0.64)


def test_two_phase_monotone_in_threshold_and_cost():
    x, y = make_events(15000, 0)
    xt, yt = make_events(15000, 1)
    m = TwoPhase.fit(x, y)
    reports = [m.report(xt, yt, t) for t in (0.03, 0.1, 0.3, 0.6)]
    assert all(a["recall"] >= b["recall"] - 1e-9 and a["sent"] >= b["sent"] for a, b in zip(reports, reports[1:]))
    assert reports[0]["cost"] == pytest.approx(two_phase_cost(len(yt), reports[0]["sent"], 0.1, 1.0))
    sample = np.random.default_rng(0).random(len(yt)) < 0.2
    est = estimate_gate_recall_from_sample(m.gate_scores(xt), yt[sample], np.flatnonzero(sample), 0.1)
    assert abs(est - np.mean(m.gate_scores(xt)[yt == 1] >= 0.1)) < 0.12


def test_offline_queue_replays_each_item_once_in_order():
    sent = []
    q = OfflineQueue(send=lambda k, x: sent.append(k) or len(sent), online=False)
    for k in ("a", "b", "b", "c"):
        assert q.request(k, np.zeros(1)) is None
    assert q.reconnect() == 4
    assert sent == ["a", "b", "c"] and q.calls == sent
    assert q.request("a", np.zeros(1)) == q.cache["a"] and len(sent) == 3


def test_contract_changes():
    base = Contract((("a", "float"), ("b", "str")), (("p", "float"),), ("x", "y"))
    assert breaking_changes(base, Contract(base.inputs, base.outputs + (("v", "str"),), base.labels)) == []
    assert classify_change(base, Contract(base.inputs, base.outputs, ("x", "y", "z"))) == "new endpoint"
    assert any("removed" in p for p in breaking_changes(base, Contract(base.inputs[:1], base.outputs, base.labels)))
    assert any("type" in p for p in breaking_changes(base, Contract((("a", "int"), ("b", "str")), base.outputs, base.labels)))
    assert any("new required" in p for p in breaking_changes(base, Contract(base.inputs + (("c", "int"),), base.outputs, base.labels)))
    d = deployment_for(base, Contract(base.inputs, base.outputs, ("x",)), "/m", "v1", "v2")
    assert d["endpoint"] == "/m-v2"


def test_expected_fixed_points_is_one_by_simulation():
    rng = np.random.default_rng(0)
    fixed = [int(np.sum(rng.permutation(8) == np.arange(8))) for _ in range(20000)]
    assert np.mean(fixed) == pytest.approx(expected_fixed_points(8), abs=0.05)
    assert np.mean(np.array(fixed) == 8) < 1e-3
