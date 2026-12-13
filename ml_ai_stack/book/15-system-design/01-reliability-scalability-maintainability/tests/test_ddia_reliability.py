import math

import numpy as np
import pytest

from ddia_reliability import (LatencyHistogram, availability_parallel, availability_series,
                              downtime_per_year_minutes, expected_failures_per_day,
                              fanout_latencies, follower_counts, make_follow_graph, percentile,
                              prob_any_slow, sample_latencies, timeline_costs)
from ddia_reliability_solutions import (error_budget_minutes, fifo_response_times,
                                        hedged_latencies, open_vs_closed_loop,
                                        per_call_slow_budget, work_identity)


def test_percentile_matches_numpy():
    rng = np.random.default_rng(3)
    for n in [1, 2, 5, 101, 1000]:
        xs = rng.normal(size=n).tolist()
        for p in [0, 1, 25, 50, 90, 99, 99.9, 100]:
            assert percentile(xs, p) == pytest.approx(np.percentile(xs, p))


def test_percentile_rejects_bad_input():
    with pytest.raises(ValueError):
        percentile([], 50)
    with pytest.raises(ValueError):
        percentile([1.0], 101)


def test_fanout_simulation_matches_formula():
    for n in [1, 5, 50]:
        e = fanout_latencies(20_000, n, np.random.default_rng(n))
        sim = (e > 100).mean()
        se = math.sqrt(prob_any_slow(0.01, n) * (1 - prob_any_slow(0.01, n)) / 20_000)
        assert abs(sim - prob_any_slow(0.01, n)) < 4 * se


def test_prob_any_slow_edge_cases():
    assert prob_any_slow(0.0, 100) == 0.0
    assert prob_any_slow(1.0, 3) == 1.0
    assert prob_any_slow(0.01, 1) == pytest.approx(0.01)


def test_histogram_merge_is_within_one_bucket_of_exact():
    rng = np.random.default_rng(5)
    parts = [sample_latencies(5000, rng, slow_prob=sp) for sp in [0.0, 0.02, 0.1]]
    merged = None
    for s in parts:
        h = LatencyHistogram(width_ms=2.0)
        h.record(s)
        merged = h if merged is None else merged.merge(h)
    allv = np.concatenate(parts)
    assert merged.counts.sum() == len(allv)
    for p in [50, 90, 99, 99.9]:
        exact = np.percentile(allv, p, method="inverted_cdf")  # nearest rank
        assert 0 <= merged.percentile(p) - exact <= 2.0


def test_histogram_merge_rejects_mismatched_buckets():
    with pytest.raises(ValueError):
        LatencyHistogram(1.0).merge(LatencyHistogram(2.0))


def test_availability():
    assert availability_series(0.999, 0.999) == pytest.approx(0.998001)
    assert availability_parallel(0.9, 0.9) == pytest.approx(0.99)
    assert availability_parallel(0.99) == pytest.approx(0.99)
    assert downtime_per_year_minutes(0.999) == pytest.approx(525.6)
    assert expected_failures_per_day(3650, 10) == pytest.approx(1.0)


def test_follow_graph_edge_counts_balance():
    g = make_follow_graph(2000, 10, np.random.default_rng(1))
    f = follower_counts(g)
    assert f.sum() == sum(len(s) for s in g)
    assert all(u not in s for u, s in enumerate(g))  # nobody follows themselves
    assert f.max() > 20 * np.median(f)                # heavy tail


def test_timeline_cost_extremes():
    g = make_follow_graph(2000, 10, np.random.default_rng(2))
    push = timeline_costs(g, math.inf)
    pull = timeline_costs(g, -1)
    mean_followees = sum(len(s) for s in g) / len(g)
    assert push["lookups_per_read"] == 1.0
    assert push["writes_per_post"] == pytest.approx(mean_followees)
    assert pull["writes_per_post"] == 0.0
    assert pull["lookups_per_read"] == pytest.approx(1 + mean_followees)
    assert timeline_costs(g, 50)["max_writes_per_post"] <= 50


def test_per_call_slow_budget():
    p = per_call_slow_budget(0.01, 100)
    assert prob_any_slow(p, 100) == pytest.approx(0.01)
    assert p == pytest.approx(0.01 / 100, rel=0.01)
    assert per_call_slow_budget(0.05, 1) == pytest.approx(0.05)
    with pytest.raises(ValueError):
        per_call_slow_budget(1.0, 3)


def test_error_budget():
    assert error_budget_minutes(0.999) == pytest.approx(43.2)
    assert error_budget_minutes(0.99) == pytest.approx(432.0)
    assert error_budget_minutes(0.9995) == pytest.approx(21.6)


def test_hedging_cuts_tail_for_about_five_percent_more_load():
    rng = np.random.default_rng(0)
    a, b = sample_latencies(50_000, rng), sample_latencies(50_000, rng)
    r, frac = hedged_latencies(a, b, np.percentile(a, 95))
    assert frac == pytest.approx(0.05, abs=0.002)
    assert np.percentile(r, 99) < 0.8 * np.percentile(a, 99)
    assert np.all(r <= a)


@pytest.mark.parametrize("th", [math.inf, 500, 50, 5, -1])
def test_work_identity(th):
    g = make_follow_graph(2000, 10, np.random.default_rng(4))
    lhs, rhs = work_identity(g, th)
    assert lhs == pytest.approx(rhs)


def test_fifo_queue_by_hand():
    rt = fifo_response_times(np.array([0.0, 1.0, 2.0, 10.0]), np.array([5.0, 1.0, 1.0, 1.0]))
    # finishes at 5, 6, 7, 11
    assert rt.tolist() == [5.0, 5.0, 5.0, 1.0]


def test_closed_loop_hides_queueing():
    r = open_vs_closed_loop(20_000, 0.25, np.random.default_rng(0))
    assert r["closed_p95"] == pytest.approx(1.0)
    assert r["open_p95"] > 20 * r["closed_p95"]
    assert 0.4 < r["utilisation"] < 0.6
