"""Tests for chapter 14.6's autoscaling code."""
import numpy as np
import pytest

from autoscale_sim import day_of_traffic, hpa_desired, simulate
from serving_solutions import stabilized_counts


def test_hpa_hand_checked_cases():
    assert hpa_desired(4, 0.90, 0.6) == 6            # 4 * 1.5, no float spill to 7
    assert hpa_desired(4, 0.64, 0.6) == 4            # inside the 10% band
    assert hpa_desired(4, 0.54, 0.6) == 4            # exactly -10%: still inside
    assert hpa_desired(4, 0.30, 0.6) == 2
    assert hpa_desired(10, 0.99, 0.6) == 17          # ceil(16.5)
    assert hpa_desired(1, 0.0, 0.6, min_replicas=1) == 1


def test_hpa_bounds_and_errors():
    assert hpa_desired(4, 3.0, 0.6, max_replicas=10) == 10
    assert hpa_desired(4, 0.01, 0.6, min_replicas=2) == 2
    for bad in [dict(current=0, observed=1, target=1), dict(current=1, observed=-1, target=1),
                dict(current=1, observed=1, target=0)]:
        with pytest.raises(ValueError):
            hpa_desired(**bad)


def test_hpa_is_monotone_in_load():
    outs = [hpa_desired(5, u, 0.6, max_replicas=50) for u in np.linspace(0.05, 2.0, 40)]
    assert outs == sorted(outs)


def test_traffic_is_deterministic_and_has_the_planned_shape():
    a, b = day_of_traffic(3), day_of_traffic(3)
    assert np.array_equal(a, b) and len(a) == 1440
    assert a[850] > 2 * a[830]                        # the 14:00 spike
    assert a[:300].mean() < 200 and 550 < a[700:1000].mean() < 800


def test_simulation_respects_bounds_and_cost_accounting():
    rates = day_of_traffic(0)
    fixed = simulate(rates, name="f", policy="fixed", fixed=10)
    assert fixed.replica_hours == pytest.approx(10 * 24) and fixed.actions == 0
    assert set(fixed.trace) == {10}
    hpa = simulate(rates, name="h", policy="hpa", min_replicas=2, max_replicas=12)
    assert min(hpa.trace) >= 2 and max(hpa.trace) <= 12 and hpa.peak_replicas <= 12
    assert hpa.replica_hours == pytest.approx(sum(hpa.trace) / 60)


def test_stabilisation_trades_cost_for_fewer_actions_and_bad_minutes():
    rates = day_of_traffic(0)
    raw = simulate(rates, name="raw", policy="hpa", stabilization=0)
    held = simulate(rates, name="held", policy="hpa", stabilization=10)
    assert held.actions < raw.actions
    assert held.bad_share < raw.bad_share
    assert held.replica_hours > raw.replica_hours
    fixed_small = simulate(rates, name="s", policy="fixed", fixed=8)
    assert raw.replica_hours < fixed_small.replica_hours      # autoscaling is cheaper than fixed 8


def test_exercise_stabilized_counts():
    recs = [4, 9, 4, 4, 9, 4, 4, 4, 4]
    assert stabilized_counts(recs, 0, 4) == recs
    assert stabilized_counts(recs, 3, 4) == [4, 9, 9, 9, 9, 9, 9, 9, 4]
