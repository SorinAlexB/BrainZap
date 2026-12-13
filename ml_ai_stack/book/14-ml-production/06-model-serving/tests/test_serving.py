import json
import math
import urllib.error
import urllib.request

import numpy as np
import pytest

from serving import (DynamicBatcher, ModelServer, fanout_slow_prob, latency_summary,
                     percentile, simulate_batching)
from serving_solutions import (RangeGuard, choose_max_wait, concurrency_needed, extra_load,
                               hedged_latencies, mm1_time_in_system, nearest_rank_percentile)


def double(X):
    return X.sum(axis=1) * 2


def call(server, path, body=None):
    req = urllib.request.Request(server.url + path, method="POST" if body is not None else "GET",
                                 data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_percentile_matches_numpy():
    rng = np.random.default_rng(0)
    xs = rng.exponential(1.0, 57).tolist()
    for q in (0, 1, 25, 50, 90, 99, 100):
        assert percentile(xs, q) == pytest.approx(np.percentile(xs, q))
    with pytest.raises(ValueError):
        percentile([], 50)
    with pytest.raises(ValueError):
        percentile([1.0], 101)


def test_latency_summary_and_fanout():
    s = latency_summary([12, 11, 13, 12, 14, 11, 12, 250, 13, 12])
    assert s["mean"] == 36.0 and s["p50"] == 12.0 and s["max"] == 250
    assert s["p50"] <= s["p95"] <= s["p99"] <= s["max"]
    assert fanout_slow_prob(0.01, 1) == pytest.approx(0.01)
    assert fanout_slow_prob(0.01, 100) == pytest.approx(0.634, abs=1e-3)


def test_server_endpoints_and_validation():
    server = ModelServer(double, n_features=2, metadata={"version": 7}).start()
    try:
        assert call(server, "/health") == (200, {"status": "ok"})
        assert call(server, "/metadata") == (200, {"version": 7})
        assert call(server, "/nope")[0] == 404
        code, body = call(server, "/predict", {"instances": [[1, 2], [3, 4.5]]})
        assert code == 200 and body == {"predictions": [6.0, 15.0], "model_version": 7}
        for bad in ({"rows": []}, {"instances": []}, {"instances": [[1]]},
                    {"instances": [[1, "2"]]}, {"instances": [[True, 1]]}):
            assert call(server, "/predict", bad)[0] == 400
        assert server.counts == {"ok": 1, "bad_request": 5, "error": 0}
    finally:
        server.stop()


def test_server_reports_model_errors_as_500():
    def boom(X):
        raise RuntimeError("bug")
    server = ModelServer(boom, n_features=1, metadata={}).start()
    try:
        assert call(server, "/predict", {"instances": [[1]]}) == (500, {"error": "RuntimeError"})
        assert server.counts["error"] == 1
    finally:
        server.stop()


def test_dynamic_batcher_predictions_match_direct_call():
    b = DynamicBatcher(double, max_batch_size=8, max_wait_s=0.01)
    xs = [np.array([i, 1.0]) for i in range(40)]
    futs = [b.submit(x) for x in xs]
    got = np.array([f.result(timeout=5) for f in futs])
    b.close()
    assert np.array_equal(got, double(np.stack(xs)))
    assert sum(b.batch_sizes) == 40 and max(b.batch_sizes) <= 8


def test_simulate_batching_basic_properties():
    arrivals = np.arange(10) * 0.01
    lat, sizes = simulate_batching(arrivals, 1, 0.0, setup=0.001, per_item=0.0)
    assert sizes == [1] * 10 and np.allclose(lat, 0.001)
    # a lone burst of 4 simultaneous requests is one batch of 4
    lat, sizes = simulate_batching([0, 0, 0, 0], 8, 0.0, setup=0.002, per_item=0.001)
    assert sizes == [4] and np.allclose(lat, 0.006)
    with pytest.raises(ValueError):
        simulate_batching([1.0, 0.5], 2, 0.0, 0.0, 0.0)


def test_simulation_overload_without_batching():
    rng = np.random.default_rng(0)
    arrivals = np.cumsum(rng.exponential(1 / 800, size=2000))
    lat1, _ = simulate_batching(arrivals, 1, 0.0, 0.002, 0.0001)
    lat32, sizes = simulate_batching(arrivals, 32, 0.0, 0.002, 0.0001)
    assert lat1.mean() > 100 * lat32.mean()
    assert np.mean(sizes) > 1.5


def test_exercise_1_littles_law_and_mm1():
    assert concurrency_needed(1200, 0.025) == pytest.approx(30)
    assert [round(mm1_time_in_system(a, 100) * 1000) for a in (50, 90, 99)] == [20, 100, 1000]
    assert mm1_time_in_system(100, 100) == math.inf
    assert mm1_time_in_system(150, 100) == math.inf


def test_exercise_2_nearest_rank():
    rng = np.random.default_rng(1)
    xs = rng.normal(size=101).tolist()
    for p in (0, 1, 50, 90, 99, 100):
        assert nearest_rank_percentile(xs, p) == np.percentile(xs, p, method="inverted_cdf")
    skew = [1] * 9 + [100]
    assert nearest_rank_percentile(skew, 95) == 100
    assert abs(percentile(skew, 95) - 100) / 100 > 0.10


def test_exercise_3_choose_max_wait():
    rng = np.random.default_rng(0)
    arrivals = np.cumsum(rng.exponential(1 / 800, size=4000))
    waits = [0, 0.001, 0.002, 0.005, 0.010, 0.020]
    strict = choose_max_wait(arrivals, waits, 0.006, 32, 0.002, 0.0001)
    loose = choose_max_wait(arrivals, waits, 0.015, 32, 0.002, 0.0001)
    assert strict in waits and loose in waits
    assert loose >= strict
    # the chosen wait really meets its target
    lat, _ = simulate_batching(arrivals, 32, loose, 0.002, 0.0001)
    assert np.percentile(lat, 99) <= 0.015
    assert choose_max_wait(arrivals, waits, 1e-6, 32, 0.002, 0.0001) is None


def test_exercise_4_hedging_cuts_the_tail():
    rng = np.random.default_rng(0)
    n = 100_000

    def draw():
        slow = rng.random(n) < 0.02
        return np.where(slow, rng.exponential(0.300, n), rng.exponential(0.010, n))

    first, second = draw(), draw()
    d = float(np.percentile(first, 95))
    hedged = hedged_latencies(first, second, d)
    assert np.all(hedged <= first)
    assert np.percentile(hedged, 99) < 0.6 * np.percentile(first, 99)
    assert extra_load(first, d) == pytest.approx(0.05, abs=0.005)
    assert np.percentile(hedged, 50) == pytest.approx(np.percentile(first, 50), rel=0.05)


def test_exercise_5_range_guard():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(5000, 3))
    g = RangeGuard().fit(X)
    assert g.check(np.zeros((2, 3))) == [[], []]
    assert g.check([[0, 4000, 0], [50, 0, -50]]) == [[1], [0, 2]]
    inside = np.mean([len(r) > 0 for r in g.check(X)])
    assert inside < 0.01
