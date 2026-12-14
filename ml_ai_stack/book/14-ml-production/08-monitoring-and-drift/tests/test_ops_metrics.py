"""Tests for chapter 14.8's operational metrics and alert rules."""
import numpy as np
import pytest

from drift_solutions import windowed_rate_of_change
from ops_metrics import ChangeRule, Counter, Gauge, Histogram, MetricsRegistry, ThresholdRule, evaluate_rules


def test_counter_is_monotone():
    c = Counter()
    for n in (1, 2.5, 0):
        before = c.value
        c.inc(n)
        assert c.value >= before
    with pytest.raises(ValueError):
        c.inc(-0.1)
    g = Gauge()
    g.set(5)
    g.set(2)
    assert g.value == 2


def test_histogram_percentile_within_one_bucket_of_exact():
    rng = np.random.default_rng(0)
    xs = rng.lognormal(-3.5, 0.7, 20_000)
    edges = [0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.25, 0.5, 1.0]
    h = Histogram(edges)
    for x in xs:
        h.observe(x)
    for q in (50, 90, 95, 99):
        exact = np.percentile(xs, q)
        est = h.percentile(q)
        i = np.searchsorted(edges, exact)
        lo = edges[i - 1] if i else 0.0
        assert lo <= est <= edges[i]                      # same bucket
        assert abs(est - exact) <= edges[i] - lo
    assert sum(h.counts) == h.n == 20_000


def test_histogram_edge_cases():
    h = Histogram([1, 2, 4])
    with pytest.raises(ValueError):
        h.percentile(50)
    h.observe(100)                                        # overflow bucket
    assert h.percentile(99) == 4
    h.observe(1)                                          # on an edge belongs to the lower bucket
    assert h.counts == [1, 0, 0, 1]
    with pytest.raises(ValueError):
        Histogram([2, 1])


def test_registry_reports_counter_increases_and_resets_histograms():
    reg = MetricsRegistry()
    reg.counter("rows").inc(10)
    reg.histogram("lat", [0.1, 1]).observe(0.05)
    w0 = reg.close_window()
    reg.counter("rows").inc(7)
    w1 = reg.close_window()
    assert w0["rows"] == 10 and w1["rows"] == 7
    assert w0["lat.count"] == 1 and w1["lat.count"] == 0 and "lat.p50" not in w1


def test_threshold_rule_needs_consecutive_windows_and_clears():
    hist = [{"x": v} for v in [0, 9, 0, 9, 9, 9, 0]]
    events = evaluate_rules(hist, [ThresholdRule("hi", "x", 5, "above", 2)])
    assert events == [(4, "hi", "firing"), (6, "hi", "resolved")]
    low = evaluate_rules(hist, [ThresholdRule("lo", "x", 1, "below", 1)])
    assert [e[2] for e in low] == ["firing", "resolved", "firing", "resolved", "firing"][:len(low)]


def test_change_rule_fires_on_level_shift_only():
    hist = [{"s": v} for v in [3.0, 2.9, 3.1, 0.1, 0.1, 0.1]]
    events = evaluate_rules(hist, [ChangeRule("drop", "s", 0.5, "drop")])
    assert events == [(3, "drop", "firing"), (4, "drop", "resolved")]
    assert evaluate_rules([{"s": 1}, {"s": 2.6}], [ChangeRule("up", "s", 1.0, "rise")]) == [(1, "up", "firing")]
    assert evaluate_rules([{"s": 0}, {"s": 5}], [ChangeRule("up", "s", 1.0, "rise")]) == []   # no baseline


def test_null_count_case_and_silent_size_drop():
    rng = np.random.default_rng(0)
    reg = MetricsRegistry()
    reg.derive("null_rate", lambda w: w["nulls"] / w["rows"])
    for window in range(12):
        reg.counter("rows").inc(1000)
        reg.counter("nulls").inc(rng.binomial(1000, 0.01 if window < 7 else 0.2))
        reg.close_window()
    ev = evaluate_rules(reg.history, [ThresholdRule("nulls", "null_rate", 0.05, "above", 2)])
    assert ev == [(8, "nulls", "firing")]
    sizes = MetricsRegistry()
    for run in range(10):
        sizes.gauge("cpu").set(55)
        sizes.gauge("mem").set(11)
        sizes.gauge("out_gb").set(2.8 if run < 6 else 0.1)
        sizes.close_window()
    rules = [ThresholdRule("cpu", "cpu", 90), ThresholdRule("mem", "mem", 24), ChangeRule("size", "out_gb", 0.5)]
    assert [e[1] for e in evaluate_rules(sizes.history, rules)] == ["size", "size"]


def test_exercise_windowed_rate_of_change():
    assert windowed_rate_of_change([120, 250, 400, 30, 160]) == [120, 130, 150, 30, 130]
    assert windowed_rate_of_change([]) == []
