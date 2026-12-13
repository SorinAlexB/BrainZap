import numpy as np
import pandas as pd
import pytest

import heuristic_benchmarks as hb
from metrics_solutions import seasonal_naive_mae


def test_constant_and_rate_benchmarks_by_hand():
    y = [1.0, 2.0, 9.0]
    assert hb.constant_benchmark(y, "median")(2).tolist() == [2.0, 2.0]
    assert hb.constant_benchmark(y, "mean")(1)[0] == pytest.approx(4.0)
    rate = hb.rate_per_unit_benchmark([1.0, 3.0], [2.0, 6.0])
    assert rate([5.0])[0] == pytest.approx(10.0)


def test_lookup_mean_with_unseen_key_falls_back_to_overall_mean():
    keys = pd.DataFrame({"a": ["x", "x", "y"], "b": [1, 1, 2]})
    f = hb.lookup_mean_benchmark(keys, [2.0, 4.0, 10.0])
    out = f(pd.DataFrame({"a": ["x", "y", "z"], "b": [1, 2, 9]}))
    assert out.tolist() == [3.0, 10.0, pytest.approx(16 / 3)]


def test_classification_benchmarks():
    assert hb.base_rate_probability([0, 0, 0, 1]) == 0.25
    d = hb.label_distribution(["a", "a", "b", "c"])
    assert d == {"a": 0.5, "b": 0.25, "c": 0.25}
    assert hb.expected_accuracy_of_sampling_labels(["a", "a", "b", "c"], d) == pytest.approx(0.5 * 0.5 + 0.25 * 0.25 + 0.25 * 0.25)


def test_forecast_benchmarks():
    h = [10, 12, 11, 15, 14]
    assert hb.persistence_forecast(h).tolist() == [10, 12, 11, 15]
    assert hb.mae(h[1:], hb.persistence_forecast(h)) == pytest.approx((2 + 1 + 4 + 1) / 4)
    assert hb.same_period_last_year(list(range(15)), 12).tolist() == [0, 1, 2]
    assert seasonal_naive_mae([1, 5, 1, 5, 1, 5], 2) == 0.0


def test_maintenance_percentile_and_recommender():
    assert hb.fixed_interval_maintenance([10, 30, 31], 30).tolist() == [False, True, True]
    assert hb.percentile_anomaly_threshold(np.arange(101), 0.99) == pytest.approx(99.0)
    cat = {"a": "x", "b": "x", "c": "x", "d": "y"}
    rec = hb.most_popular_in_last_category([["a", "b"], ["b", "c"], ["b", "d"]], cat, k=2)
    assert rec("a") == ["b", "a"] and rec("d") == ["d"]


def test_panel_percentile_by_hand():
    truth = np.array([1, 1, 0, 0])
    panel = np.array([[1, 1, 0, 0], [1, 1, 0, 0], [1, 0, 0, 1]])        # majority = truth
    r = hb.panel_percentile(np.array([1, 1, 0, 1]), panel)
    assert r["raters"].tolist() == [1.0, 1.0, 0.5] and r["model"] == 0.75
    assert r["percentile"] == pytest.approx(100 / 3)
    assert hb.simulate_panel(truth, [0.0, 1.0]).tolist() == [[1, 1, 0, 0], [0, 0, 1, 1]]


def test_rate_beats_median_and_stratum_flags_the_long_trips():
    from sklearn.ensemble import GradientBoostingRegressor
    d = hb.make_trips()
    tr, te = d.iloc[:4500].reset_index(drop=True), d.iloc[4500:].reset_index(drop=True)
    rate = hb.rate_per_unit_benchmark(tr.km, tr.fare)
    assert hb.mae(te.fare, rate(te.km)) < 0.2 * hb.mae(te.fare, hb.constant_benchmark(tr.fare)(len(te)))
    X = lambda df: np.c_[df.km, df.zone == "B", df.hour]
    gb = GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=0).fit(X(tr), tr.fare)
    te["band"] = hb.length_band(tr.km, te.km)
    t = hb.per_stratum_mae(te, "band", "fare", pd.Series(gb.predict(X(te))), pd.Series(rate(te.km))).set_index("stratum")
    assert t.loc["very long", "ratio"] > 1.5 and t.loc["short", "ratio"] < 1.0

