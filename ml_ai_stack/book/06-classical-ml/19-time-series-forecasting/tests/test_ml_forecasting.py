"""Tests for 6.19 steps 11-13: global lag-feature models, strategies, leakage and intervals."""
import numpy as np

from ml_forecasting import (conformal_interval, coverage, features_at, fit_direct, fit_recursive, make_store_panel,
                            pinball_loss, predict_direct, predict_recursive, seasonal_naive)


def test_panel_shape_and_new_stores_have_no_early_history():
    p = make_store_panel(n_stores=8, n_days=200, n_new=2, new_history=60)
    assert p.sales.shape == (8, 200)
    assert np.isnan(p.sales[-1, :139]).all() and not np.isnan(p.sales[-1, 140:]).any()
    assert not np.isnan(p.sales[0]).any()


def test_features_use_only_the_past_unless_leak_is_requested():
    p = make_store_panel(n_stores=3, n_days=200, n_new=0)
    before = features_at(p, 0, 100, 5)
    scrambled = p.sales.copy()
    scrambled[0, 101:] = 1e6
    assert np.allclose(features_at(p, 0, 100, 5, history=scrambled[0]), before)
    leaky = features_at(p, 0, 100, 5, leak=True)
    assert not np.allclose(features_at(p, 0, 100, 5, history=scrambled[0], leak=True), leaky)


def test_features_need_28_days_of_history():
    p = make_store_panel(n_stores=4, n_days=200, n_new=1, new_history=40)
    assert features_at(p, 3, 170, 1) is None
    assert features_at(p, 3, 190, 1) is not None


def test_global_model_beats_seasonal_naive():
    p = make_store_panel(n_stores=12, n_days=300, n_new=0, seed=1)
    H = 7
    models = fit_direct(p, range(12), range(28, 250, 3), range(1, H + 1))
    err = base = 0.0
    for s in range(12):
        for t in (260, 275, 290 - H):
            y = p.sales[s, t + 1:t + 1 + H]
            err += np.abs(y - predict_direct(models, p, s, t)).sum()
            base += np.abs(y - seasonal_naive(p, s, t, H)).sum()
    assert err / base < 0.9


def test_recursive_forecast_has_the_right_length_and_scale():
    p = make_store_panel(n_stores=6, n_days=250, n_new=0, seed=2)
    model = fit_recursive(p, range(6), range(28, 200, 3))
    fc = predict_recursive(model, p, 0, 220, 10)
    assert fc.shape == (10,) and np.all(fc > 0)
    assert 0.5 < fc.mean() / p.sales[0, 193:221].mean() < 2


def test_pinball_loss_is_minimised_at_the_quantile():
    y = np.random.default_rng(0).normal(size=20_000)
    grid = np.linspace(-2, 2, 81)
    best = grid[np.argmin([pinball_loss(y, np.full_like(y, q), 0.9) for q in grid])]
    assert abs(best - 1.2816) < 0.08


def test_conformal_interval_covers_at_the_requested_level():
    r = np.random.default_rng(3)
    calib = r.normal(0, 0.1, 500)
    future = r.normal(0, 0.1, 5000)
    lo, hi = conformal_interval(np.ones(5000), calib, level=0.8)
    assert abs(coverage(1 + future, lo, hi) - 0.8) < 0.04


def test_exercise6_leakage_audit_separates_honest_and_leaky_features():
    from forecast_solutions import future_invariant

    p = make_store_panel(n_stores=3, n_days=200, n_new=0)
    honest = lambda pan, s, t, h, hist: features_at(pan, s, t, h, history=hist)
    leaky = lambda pan, s, t, h, hist: features_at(pan, s, t, h, history=hist, leak=True)
    incl_target = lambda pan, s, t, h, hist: np.array([hist[t + h - 6:t + h + 1].mean()])
    assert future_invariant(p, 0, 100, 5, honest)
    assert not future_invariant(p, 0, 100, 5, leaky)
    assert not future_invariant(p, 0, 100, 5, incl_target)
