import math

import numpy as np
import pytest
from scipy import stats

from sysmethod_calc import (Q, Workload, downtime_budget, effective_latency, littles_law,
                            mm1_mean_response, mm1_response_percentile, round_sig, servers_needed,
                            simulate_mm1, zipf_cache_hit_rate)
from sysmethod_solutions import (cache_size_for_hit_rate, connections_needed,
                                 max_utilization_for_p99, photo_service_estimate, serving_estimate)


def test_unit_conversions():
    assert Q(1_000_000, "req/day").to("req/s") == pytest.approx(1e6 / 86400)
    assert Q(10, "Gbit/s").to("GB/s") == pytest.approx(1.25)
    assert Q(5, "TB").to("GB") == pytest.approx(5000)
    assert Q(1, "GiB").to("MiB") == pytest.approx(1024)


def test_unit_errors():
    with pytest.raises(ValueError):
        Q(5, "GB") + Q(3, "s")
    with pytest.raises(ValueError):
        Q(100, "MB/s").to("req/s")


def test_multiplication_combines_units():
    rate = Q(70_000, "req/s")
    assert (rate * Q(20, "ms")).to("req") == pytest.approx(1400)
    assert (Q(300, "B/event") * Q(2, "event/s")).to("B/s") == pytest.approx(600)


def test_round_sig():
    assert round_sig(23148.1, 2) == 23000
    assert round_sig(0.0123456, 3) == pytest.approx(0.0123)
    assert round_sig(0, 2) == 0.0


def test_workload_matches_hand_arithmetic():
    w = Workload(50e6, 40, 300, peak_factor=3.0, retention_days=90, replication=3, storage_overhead=1.3)
    assert w.events_per_day().to("event/day") == pytest.approx(2e9)
    assert w.avg_rate().to("event/s") == pytest.approx(2e9 / 86400)
    assert w.peak().to("event/s") == pytest.approx(3 * 2e9 / 86400)
    assert w.storage().to("TB") == pytest.approx(2e9 * 300 * 90 * 3 * 1.3 / 1e12)
    rep = w.report()
    assert rep["stored_TB"] == 210 and rep["peak_events_per_s"] == 69000


def test_littles_law_and_servers_and_downtime():
    assert littles_law(Q(70_000, "req/s"), Q(20, "ms")).to("req") == pytest.approx(1400)
    assert servers_needed(Q(6944.4, "req/s"), Q(3000, "req/s"), 0.6, 1) == 5
    assert downtime_budget(0.999, Q(30, "day")).to("min") == pytest.approx(43.2)
    with pytest.raises(ValueError):
        servers_needed(Q(1, "req/s"), Q(1, "req/s"), 0.0)


def test_mm1_formulas_against_scipy_and_simulation():
    lam, mu = 90.0, 100.0
    assert mm1_mean_response(lam, mu) == pytest.approx(0.1)
    assert mm1_response_percentile(lam, mu, 0.99) == pytest.approx(stats.expon(scale=1 / (mu - lam)).ppf(0.99))
    assert mm1_mean_response(100, 100) == math.inf
    r = simulate_mm1(50, 100, 100_000, seed=1)
    assert r.mean() == pytest.approx(mm1_mean_response(50, 100), rel=0.05)
    assert np.percentile(r, 99) == pytest.approx(mm1_response_percentile(50, 100, 0.99), rel=0.07)


def test_zipf_cache_hit_rate_against_simulation():
    n, c = 20_000, 200
    p = 1.0 / np.arange(1, n + 1)
    p /= p.sum()
    draws = np.random.default_rng(0).choice(n, size=100_000, p=p)
    assert np.mean(draws < c) == pytest.approx(zipf_cache_hit_rate(n, c), abs=0.01)
    assert zipf_cache_hit_rate(10, 10) == pytest.approx(1.0)
    assert effective_latency(0.5, 1.0, 21.0) == pytest.approx(11.0)


def test_serving_estimate():
    r = serving_estimate(5e6, 4, 4, 2000)
    assert r["avg_rps"] == pytest.approx(2e7 / 86400)
    assert r["peak_rps"] == pytest.approx(4 * 2e7 / 86400)
    assert r["peak_gbit_s"] == pytest.approx(4 * 2e7 / 86400 * 2000 * 8 / 1e9)


def test_connections_needed():
    assert connections_needed(2000, 50) == pytest.approx(100)


def test_max_utilization_for_p99():
    rho = max_utilization_for_p99(100.0, 0.2)
    assert rho == pytest.approx(1 - math.log(100) / 20)
    assert mm1_response_percentile(rho * 100, 100, 0.99) == pytest.approx(0.2)
    with pytest.raises(ValueError):
        max_utilization_for_p99(100.0, 0.01)


def test_cache_size_for_hit_rate():
    n = 100_000
    for target in [0.5, 0.7, 0.9]:
        c = cache_size_for_hit_rate(n, target)
        assert zipf_cache_hit_rate(n, c) >= target - 1e-9
        assert zipf_cache_hit_rate(n, c - 1) < target
    assert cache_size_for_hit_rate(10, 1.0) == 10
    with pytest.raises(ValueError):
        cache_size_for_hit_rate(10, 0)


def test_photo_service_estimate():
    r = photo_service_estimate(10e6, 3, 0.2, 3, 50, 200, 3, 0.95)
    assert r["uploads_per_s_peak"] == round_sig(10e6 / 86400 * 3, 2)
    assert r["new_storage_PB_per_year"] == round_sig(10e6 * 365 * 3 * 1.2 * 3 / 1e9, 2)
    egress = 10e6 * 50 / 86400 * 3 * 200e3 * 8 / 1e9
    assert r["egress_gbit_s_peak"] == round_sig(egress, 2)
    assert r["origin_gbit_s_peak"] == round_sig(egress * 0.05, 2)
