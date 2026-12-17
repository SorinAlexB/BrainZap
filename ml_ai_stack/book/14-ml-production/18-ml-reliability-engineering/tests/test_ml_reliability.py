"""Tests for chapter 14.18: error budgets, burn rates and alert rules, quality detection,
fallback chains, the guarded scorer and the exercise solutions."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE / "solutions"))

from ml_reliability import (MINUTES_PER_DAY, GuardedScorer, Incident, Tier, alert_episodes,  # noqa: E402
                            auc, burn_rate, detect_day, error_budget, evaluate_alerts,
                            inject_outage, make_credit_data, make_traffic, multiwindow_alert,
                            quality_signals, serve_with_fallbacks, threshold_alert)
from ml_reliability_solutions import (allowed_bad_minutes, auc_by_model_age, best_timeout,  # noqa: E402
                                      budget_spent_before_alert, chain_availability,
                                      days_to_exhaust, factor_for, max_model_age)

D = MINUTES_PER_DAY
INC = [Incident(5 * D, 30, 0.2, "outage")]


def test_error_budget_arithmetic():
    total = np.full(1000, 100)
    bad = np.zeros(1000, int)
    bad[:50] = 1                                          # 50 failures of 100,000
    r = error_budget(total, bad, slo=0.999)
    assert r["allowed_failures"] == 100 and r["budget_used"] == 0.5


def test_burn_rate_matches_pandas_and_constant_rate():
    total, bad = make_traffic(days=3, incidents=INC[:0], seed=5)
    ref = (pd.Series(bad).rolling(30, min_periods=1).sum()
           / pd.Series(total).rolling(30, min_periods=1).sum() / 0.001)
    np.testing.assert_allclose(burn_rate(total, bad, 30, 0.999), ref.to_numpy())
    flat_total = np.full(500, 1000)
    flat_bad = np.full(500, 2)                            # 0.2% errors = burn rate 2 for a 99.9% SLO
    np.testing.assert_allclose(burn_rate(flat_total, flat_bad, 60, 0.999), 2.0)


def test_multiwindow_pages_on_outage_not_on_blips():
    total, bad = make_traffic(days=10, incidents=INC, blips=30, seed=1)
    multi = evaluate_alerts(multiwindow_alert(total, bad, 0.999), INC)
    naive = evaluate_alerts(threshold_alert(total, bad, 0.999), INC)
    assert multi["false_pages"] == 0 and multi["minutes_to_detect"]["outage"] is not None
    assert multi["minutes_to_detect"]["outage"] <= 10
    assert naive["false_pages"] > 10


def test_alert_stops_soon_after_the_problem():
    total, bad = make_traffic(days=10, incidents=INC, blips=0, seed=2)
    (start, end), = alert_episodes(multiwindow_alert(total, bad, 0.999))
    assert INC[0].start_min <= start and end <= INC[0].start_min + INC[0].duration_min + 30


def test_alert_episodes_merge():
    fire = np.zeros(200, bool)
    fire[[10, 11, 30, 150]] = True
    assert alert_episodes(fire, merge_gap_min=30) == [(10, 30), (150, 150)]
    assert alert_episodes(np.zeros(5, bool)) == []


def test_proxy_detects_before_labels():
    q = quality_signals()
    lab = detect_day(q["correct"], 30, 3, -1, q["day"] + 14)
    prox = detect_day(q["score_mean"], 30, 3, +1)
    assert lab[0] >= 54 and 40 <= prox[0] < lab[0]


def test_fallback_chain_raises_availability_and_quality():
    tiers = [Tier("m", 45, 0.5, 0.01, 0.91), Tier("s", 8, 0.4, 0.002, 0.86), Tier("r", 0.5, 0.2, 0.0, 0.7)]
    alone = serve_with_fallbacks(tiers[:1], [150], 150, n=20_000)
    chain = serve_with_fallbacks(tiers, [120, 25, 5], 150, n=20_000)
    tight = serve_with_fallbacks(tiers, [80, 25, 5], 150, n=20_000)
    assert chain["availability"] > alone["availability"] and chain["quality"] > alone["quality"]
    assert tight["p99_ms"] < chain["p99_ms"] and tight["quality"] < chain["quality"]
    assert sum(chain["share"].values()) == pytest.approx(chain["availability"], abs=1e-3)
    assert chain["p99_ms"] <= 150


def test_guard_keeps_scores_honest_under_feature_outage():
    x, y = make_credit_data(n=8000)
    g = GuardedScorer([3, 4]).fit(x[:4000], y[:4000])
    xt, yt = x[4000:], y[4000:]
    broken = inject_outage(xt, [3, 4], 0.3)
    unguarded, _ = g.score(broken, guard=False)
    guarded, fb = g.score(broken)
    assert auc(yt, guarded) > auc(yt, unguarded)
    assert abs(guarded.mean() - yt.mean()) < abs(unguarded.mean() - yt.mean())
    assert fb.mean() == pytest.approx(0.3, abs=0.03)
    same, none = g.score(xt)
    assert not none.any()


def test_solutions():
    assert allowed_bad_minutes(0.999, 30) == pytest.approx(43.2)
    assert days_to_exhaust(14.4) == pytest.approx(30 / 14.4)
    assert budget_spent_before_alert(14.4, 1) == pytest.approx(0.02)
    assert budget_spent_before_alert(6, 6) == pytest.approx(0.05)
    assert budget_spent_before_alert(1, 72) == pytest.approx(0.10)
    assert factor_for(0.02, 1) == pytest.approx(14.4)
    assert chain_availability([0.01, 0.002]) == pytest.approx(0.99998)
    tiers = [Tier("m", 45, 0.5, 0.01, 0.91), Tier("s", 8, 0.4, 0.002, 0.86), Tier("r", 0.5, 0.2, 0.0, 0.7)]
    t, r = best_timeout(tiers, [60, 80, 120], 150, 100, [25, 5])
    assert t == 80 and r["p99_ms"] <= 100
    aucs = auc_by_model_age([0, 30, 90])
    assert aucs[0] > aucs[30] > aucs[90]
    assert max_model_age(aucs, 0.7) == 30
