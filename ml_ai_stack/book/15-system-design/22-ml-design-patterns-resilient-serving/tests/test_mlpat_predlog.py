import hashlib

import numpy as np
import pytest

from mlpat_predlog import (PredictionLogger, add_outcomes, input_hash, keep_input, open_prediction_log, outcome_by_action,
                           per_model_version, per_server, sampled_inputs, top_k_explanation)
from mlpat_retrain_lag import make_stream, mean_accuracy, online_fit
from mlpat_continued_eval import make_drifting_data


def filled_log(n=3000, rate=0.05):
    con = open_prediction_log()
    loggers = {s: PredictionLogger(con, s, rate) for s in ("a", "b", "c")}
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 3))
    p = 1 / (1 + np.exp(-2 * X[:, 0]))
    for i in range(n):
        server = "abc"[i % 3]
        action = "block" if p[i] >= 0.8 else "allow"
        loggers[server].log(f"r{i}", float(i), "m", "v2" if server == "c" else "v1", X[i], p[i], action)
    return con, X, p


def test_pooling_across_servers_per_model_version():
    con, X, p = filled_log()
    rows = {(m, v): (s, n) for m, v, s, n, _ in per_model_version(con)}
    assert rows == {("m", "v1"): (2, 2000), ("m", "v2"): (1, 1000)}
    assert per_server(con) == [("a", "v1", 1000), ("b", "v1", 1000), ("c", "v2", 1000)]
    mean_v1 = [r for r in per_model_version(con) if r[1] == "v1"][0][4]
    assert mean_v1 == pytest.approx(np.mean([p[i] for i in range(3000) if i % 3 != 2]))


def test_sampling_rate_determinism_and_unbiasedness():
    con, X, p = filled_log(6000, 0.05)
    stored = sampled_inputs(con)
    assert abs(len(stored) / 6000 - 0.05) < 0.012
    assert all(keep_input(f"r{i}", 0.05) == (con.execute("SELECT input_json IS NOT NULL FROM prediction_log WHERE request_id=?", (f"r{i}",)).fetchone()[0] == 1)
               for i in range(0, 6000, 97))
    means = [X[[keep_input(f"run{k}-r{i}", 0.05) for i in range(6000)], 0].mean() for k in range(60)]
    assert abs(np.mean(means) - X[:, 0].mean()) < 0.02
    assert not keep_input("x", 0.0) and keep_input("x", 1.0)


def test_hash_is_always_logged_and_matches_stored_input():
    con, X, _ = filled_log(300, 1.0)
    h, js = con.execute("SELECT input_hash, input_json FROM prediction_log WHERE request_id='r5'").fetchone()
    assert h == input_hash(X[5]) and np.allclose(np.array(__import__("json").loads(js)), X[5], atol=1e-6)
    con2, _, _ = filled_log(300, 0.0)
    assert con2.execute("SELECT COUNT(input_json), COUNT(input_hash) FROM prediction_log").fetchone() == (0, 300)


def test_outcomes_by_action_show_that_blocked_rows_are_not_comparable():
    con, X, p = filled_log(6000)
    rng = np.random.default_rng(1)
    truth = (rng.random(6000) < p).astype(int)
    outcome = np.where(p >= 0.8, 0, truth)                     # blocking prevents the outcome
    add_outcomes(con, {f"r{i}": int(outcome[i]) for i in range(6000) if i < 5000})   # the last 1000 have no label yet
    table = {a: (n, mp, rate) for a, n, mp, rate in outcome_by_action(con)}
    assert table["allow"][0] + table["block"][0] == 5000                      # unlabelled rows are left out
    assert abs(table["allow"][1] - table["allow"][2]) < 0.03                  # calibrated where nothing was done
    assert table["block"][2] == 0.0 and table["block"][1] > 0.8
    assert sum(n for _, n, _, _ in outcome_by_action(con, "v2")) < 5000


def test_top_k_explanation():
    assert top_k_explanation(np.array([0.1, -0.5, 0.3]), ["a", "b", "c"], 2) == {"b": -0.5, "c": 0.3}


def test_staler_labels_lower_accuracy_and_slower_retraining_hurts():
    X, y, d = make_stream(200, 60, 0.43)
    fast_short = mean_accuracy(1, 1, X, y, d)
    fast_long = mean_accuracy(1, 30, X, y, d)
    slow_long = mean_accuracy(30, 30, X, y, d)
    assert fast_short > fast_long > slow_long
    assert fast_short - fast_long > 0.02


def test_online_learning_depends_on_order_and_replays_exactly():
    x, y = make_drifting_data(3000, 0.0, seed=5)
    a = online_fit(x, y, np.arange(3000))
    b = online_fit(x, y, np.random.default_rng(1).permutation(3000))
    a2 = online_fit(x, y, np.arange(3000))
    assert not np.array_equal(a.coef_, b.coef_)
    assert np.array_equal(a.coef_, a2.coef_) and np.array_equal(a.intercept_, a2.intercept_)


def test_exercise_solutions_lag_and_order():
    from mlpat_serving_solutions import earliest_detection_day, order_sensitivity
    assert earliest_detection_day(10, 14, [0, 7, 14, 21]) == 7 + 6 + 14
    with pytest.raises(ValueError):
        earliest_detection_day(40, 14, [0, 7])
    x, y = make_drifting_data(2000, 0.0, seed=2)
    online, full = order_sensitivity(x, y, 4)
    assert full == 0.0 and online > 0.0
