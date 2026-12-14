"""Tests for 6.19 step 10: aggregation, coherent hierarchies, two-stage forecasts."""
import numpy as np

from forecast_levels import (bottom_up, incoherence, make_load, make_regions, split_by_profile, top_down,
                             total_relative_error, two_stage_forecast, weekday_mean_forecast)


def test_relative_error_of_a_total_shrinks_like_inverse_sqrt_n():
    e1, e100, e10k = (total_relative_error(n) for n in (1, 100, 10_000))
    assert e1 > e100 > e10k
    assert abs(e100 / e1 - 0.1) < 0.02 and abs(e10k / e100 - 0.1) < 0.02


def _fc():
    Y = make_regions()
    tr = Y[:-28]
    ch = np.column_stack([weekday_mean_forecast(tr[:, j], 7, 4) for j in range(3)])
    return tr, ch, weekday_mean_forecast(tr.sum(axis=1), 7, 12)


def test_independent_forecasts_are_incoherent_and_both_fixes_are_coherent():
    tr, ch, tot = _fc()
    assert np.abs(incoherence(ch, tot)).max() > 1.0
    c1, t1 = bottom_up(ch)
    c2, t2 = top_down(tot, tr)
    assert np.allclose(incoherence(c1, t1), 0) and np.allclose(incoherence(c2, t2), 0)
    assert np.allclose(t2, tot) and np.allclose(c1, ch)


def test_top_down_shares_are_historical_shares_and_sum_to_one():
    tr, _, tot = _fc()
    c, _ = top_down(tot, tr)
    shares = c[0] / tot[0]
    assert np.isclose(shares.sum(), 1.0) and np.allclose(shares, tr.sum(axis=0) / tr.sum())


def test_profile_split_keeps_daily_totals():
    prof = np.array([1, 1, 2, 4, 2, 1, 1, 1.0])
    out = split_by_profile(np.array([80.0, 160.0]), prof)
    assert out.shape == (2, 8) and np.allclose(out.sum(axis=1), [80, 160]) and out[0, 3] == 80 * 4 / 13


def test_two_stage_improves_the_next_day_and_not_much_later():
    data = make_load(2400)
    one, two = [], []
    for s in range(800, 2300, 21):
        b, c = two_stage_forecast(slice(0, s), slice(s, s + 7), data, 7)
        y = data[3][s:s + 7]
        one.append(np.abs(b - y)); two.append(np.abs(c - y))
    one, two = np.mean(one, axis=0), np.mean(two, axis=0)
    assert two[0] < one[0] * 0.85 and abs(two[6] - one[6]) < 0.1 * one[6]
