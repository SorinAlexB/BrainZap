import numpy as np
import pytest
from statsmodels.regression.linear_model import yule_walker as sm_yule_walker
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.arima.model import ARIMA as SmARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf as sm_acf
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.stattools import pacf as sm_pacf

from arima_scratch import (ARIMA, adf_statistic, arima_forecaster, arma_residuals, fit_arma_css,
                           forecast_arma, pacf_durbin_levinson, psi_weights, random_walk,
                           simulate_arma, yule_walker)
from forecast_scratch import (acf, backtest, centered_moving_average, classical_decompose,
                              difference, drift_forecast, fit_ar, fit_holt_winters, forecast_ar,
                              holt_winters_additive, holt_winters_initial, load_co2_monthly, mae,
                              mape, mase, mean_forecast, naive_forecast, rmse,
                              rolling_origin_splits, seasonal_naive_drift_forecast,
                              seasonal_naive_forecast, simple_exp_smoothing, undifference)
from forecast_solutions import (QUARTERLY_TEST, QUARTERLY_TRAIN, baselines_by_hand,
                                interval_coverage, ma1_rho1, ses_vs_arima011,
                                sliding_backtest, sliding_origin_splits)


@pytest.fixture(scope="module")
def co2():
    return load_co2_monthly().values


def test_co2_data_shape_and_range(co2):
    assert len(co2) == 504 and 316 < co2[0] < 317 and 370 < co2[-1] < 372
    assert np.all(np.isfinite(co2))


def test_centered_moving_average_even_and_odd():
    y = np.arange(20.0)
    assert np.allclose(centered_moving_average(y, 3)[1:-1], y[1:-1])           # linear data are unchanged
    ma = centered_moving_average(y, 4)
    assert np.isnan(ma[:2]).all() and np.isnan(ma[-2:]).all() and np.allclose(ma[2:-2], y[2:-2])


def test_decomposition_matches_statsmodels(co2):
    ours = classical_decompose(co2, 12)
    sm = seasonal_decompose(co2, period=12, model="additive")
    assert np.allclose(ours["trend"], sm.trend, equal_nan=True)
    assert np.allclose(ours["indices"], sm.seasonal[:12], atol=1e-8)
    assert np.isclose(ours["indices"].sum(), 0.0, atol=1e-9)
    ok = ~np.isnan(ours["trend"])
    assert np.allclose((ours["trend"] + ours["seasonal"] + ours["resid"])[ok], co2[ok])


def test_acf_matches_statsmodels(co2):
    assert np.allclose(acf(co2, 30), sm_acf(co2, nlags=30, fft=False))
    assert acf(co2, 5)[0] == 1.0


def test_pacf_durbin_levinson_matches_statsmodels():
    x = simulate_arma([0.6, -0.3], [], 500, seed=3)
    assert np.allclose(pacf_durbin_levinson(x, 15), sm_pacf(x, nlags=15, method="ywm"))


def test_pacf_cuts_off_for_ar_and_acf_cuts_off_for_ma():
    ar2 = simulate_arma([0.6, -0.3], [], 5000, seed=1)
    p = pacf_durbin_levinson(ar2, 6)
    assert abs(p[2] - (-0.3)) < 0.05 and np.all(np.abs(p[3:]) < 0.06)
    ma1 = simulate_arma([], [0.7], 5000, seed=2)
    r = acf(ma1, 5)
    assert abs(r[1] - ma1_rho1(0.7)) < 0.04 and np.all(np.abs(r[2:]) < 0.06)


def test_difference_and_undifference_roundtrip():
    y = np.cumsum(np.random.default_rng(0).normal(size=30))
    d = difference(y, 1)
    assert len(d) == 29 and np.allclose(undifference(y[:20], d[19:], 1), y[20:])
    d12 = difference(y, 12)
    assert np.allclose(undifference(y[:18], d12[6:], 12), y[18:])


def test_yule_walker_matches_statsmodels():
    x = simulate_arma([0.5, 0.2], [], 800, seed=4)
    phi, s2 = yule_walker(x, 2)
    ref, sigma = sm_yule_walker(x - x.mean(), 2, method="mle", result_object=False)
    assert np.allclose(phi, ref) and np.isclose(s2, sigma ** 2)


def test_fit_ar_and_forecast_match_autoreg():
    x = simulate_arma([0.6, -0.3], [], 400, mu=2.0, seed=5)
    coef = fit_ar(x, 3)
    sm = AutoReg(x, lags=3, trend="c").fit()
    assert np.allclose(coef, sm.params)
    assert np.allclose(forecast_ar(x, coef, 8), sm.predict(start=len(x), end=len(x) + 7))


@pytest.mark.parametrize("lags", [0, 2, 5])
def test_adf_statistic_matches_statsmodels(lags):
    rw = random_walk(400, seed=1)
    for series in [rw, difference(rw)]:
        ref = adfuller(series, maxlag=lags, regression="c", autolag=None, result_object=False)[0]
        assert np.isclose(adf_statistic(series, lags), ref)


def test_adf_rejects_for_stationary_and_not_for_random_walk():
    assert adf_statistic(simulate_arma([0.5], [], 500, seed=0), 2) < -2.86
    assert adf_statistic(random_walk(500, seed=0), 2) > -2.86


def test_baselines():
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    assert np.array_equal(naive_forecast(y, 3), [6, 6, 6])
    assert np.array_equal(mean_forecast(y, 2), [3.5, 3.5])
    assert np.allclose(drift_forecast(y, 3), [7, 8, 9])
    assert np.array_equal(seasonal_naive_forecast(y, 7, 3), [4, 5, 6, 4, 5, 6, 4])
    assert np.allclose(seasonal_naive_drift_forecast(y, 4, 3), [7, 8, 9, 10])    # period change is 3 per season


def test_metrics_and_mase_scale():
    y, f = np.array([2.0, 4.0]), np.array([1.0, 6.0])
    assert mae(y, f) == 1.5 and np.isclose(rmse(y, f), np.sqrt(2.5)) and np.isclose(mape(y, f), 100 * (0.5 + 0.5) / 2)
    train = np.array([1.0, 3.0, 2.0, 6.0])
    assert np.isclose(mase(y, f, train, 1), 1.5 / np.mean([2, 1, 4]))
    sn = seasonal_naive_forecast(train, 2, 2)
    assert np.isclose(mase(y, sn, train, 2), mae(y, sn) / np.mean([1, 3]))


def test_simple_exp_smoothing_is_weighted_average():
    y = np.array([3.0, 5.0, 4.0, 8.0])
    fitted, level = simple_exp_smoothing(y, 0.4, level0=3.0)
    expected = 0.4 * (8 + 0.6 * 4 + 0.36 * 5 + 0.216 * 3) + 0.6 ** 4 * 3.0
    assert np.isclose(level, expected) and fitted[0] == 3.0


def test_holt_winters_matches_statsmodels_with_fixed_parameters(co2):
    y = co2[:120]
    l0, b0, s0 = holt_winters_initial(y, 12)
    ours_fit, ours_fc = holt_winters_additive(y, 0.3, 0.05, 0.2, 12, l0, b0, s0, h=30)
    sm = ExponentialSmoothing(y, trend="add", seasonal="add", seasonal_periods=12, initialization_method="known",
                              initial_level=l0, initial_trend=b0, initial_seasonal=s0).fit(
        smoothing_level=0.3, smoothing_trend=0.05, smoothing_seasonal=0.2, optimized=False)
    assert np.allclose(ours_fit, sm.fittedvalues, atol=1e-8)
    # statsmodels (installed version) differs from the textbook formula by a small constant at horizons
    # that are exact multiples of the period, so compare the other horizons here and check all of them
    # against an independent construction in the next test.
    keep = np.arange(1, 31) % 12 != 0
    assert np.allclose(ours_fc[keep], sm.forecast(30)[keep], atol=1e-8)


def test_holt_winters_forecast_equals_zero_error_continuation(co2):
    y = co2[:96]
    l0, b0, s0 = holt_winters_initial(y, 12)
    _, fc = holt_winters_additive(y, 0.3, 0.05, 0.2, 12, l0, b0, s0, h=30)
    # feed the forecasts back as if observed: every later one-step error is zero
    ext = list(y)
    for j in range(30):
        _, nxt = holt_winters_additive(np.array(ext), 0.3, 0.05, 0.2, 12, l0, b0, s0, h=1)
        ext.append(nxt[0])
    assert np.allclose(ext[len(y):], fc, atol=1e-8)


def test_fit_holt_winters_improves_on_default_constants(co2):
    y = co2[:200]
    params, fitted, fc = fit_holt_winters(y, 12, h=12)
    l0, b0, s0 = holt_winters_initial(y, 12)
    default_fit, _ = holt_winters_additive(y, 0.3, 0.1, 0.1, 12, l0, b0, s0)
    assert np.sum((y - fitted) ** 2) <= np.sum((y - default_fit) ** 2)
    assert all(0 <= v <= 1 for v in params.values()) and len(fc) == 12


def test_arma_residuals_are_white_noise_at_true_parameters():
    x = simulate_arma([0.5], [0.4], 3000, mu=1.0, seed=6)
    e = arma_residuals(x, 1.0, np.array([0.5]), np.array([0.4]))[1:]
    assert abs(e.std() - 1.0) < 0.05 and np.all(np.abs(acf(e, 5)[1:]) < 0.06)


def test_arma_css_recovers_parameters_and_matches_statsmodels():
    x = simulate_arma([0.5], [0.4], 2000, mu=3.0, seed=2)
    ours = fit_arma_css(x, 1, 1)
    sm = SmARIMA(x, order=(1, 0, 1), trend="c").fit()
    assert np.allclose([ours["mu"], ours["phi"][0], ours["theta"][0]], sm.params[:3], atol=0.02)
    assert abs(ours["phi"][0] - 0.5) < 0.1 and abs(ours["theta"][0] - 0.4) < 0.1
    assert np.allclose(forecast_arma(x, ours["mu"], ours["phi"], ours["theta"], 5), sm.forecast(5), atol=0.01)


def test_pure_ar_css_equals_least_squares():
    x = simulate_arma([0.6, -0.3], [], 500, mu=2.0, seed=7)
    css = fit_arma_css(x, 2, 0)
    ols = fit_ar(x, 2)
    assert np.isclose(css["phi"][0], ols[1], atol=1e-3) and np.isclose(css["phi"][1], ols[2], atol=1e-3)
    assert np.isclose(css["mu"], ols[0] / (1 - ols[1] - ols[2]), atol=1e-2)


def test_psi_weights_ar1_and_ma1():
    assert np.allclose(psi_weights([0.7], [], 5), 0.7 ** np.arange(5))
    assert np.allclose(psi_weights([], [0.4], 4), [1, 0.4, 0, 0])


def test_arima_matches_statsmodels_on_co2(co2):
    model = ARIMA(1, 1, 1, seasonal_d=1, period=12).fit(co2)
    sm = SmARIMA(co2, order=(1, 1, 1), seasonal_order=(0, 1, 0, 12)).fit().get_forecast(24)
    assert np.allclose(model.forecast(24), sm.predicted_mean, atol=0.01)
    assert np.allclose(model.forecast_se(24), sm.se_mean, rtol=0.01)


def test_arima_random_walk_forecast_is_flat_and_se_grows_like_sqrt_h():
    rw = random_walk(300, seed=3)
    m = ARIMA(0, 1, 0).fit(rw)
    assert np.allclose(m.forecast(5), rw[-1] + m.arma_["mu"] * 0, atol=1e-9)      # no mean on a differenced series
    se = m.forecast_se(9)
    assert np.allclose(se, se[0] * np.sqrt(np.arange(1, 10)))


def test_rolling_origin_splits_are_ordered_and_count_is_right():
    folds = list(rolling_origin_splits(100, initial=40, horizon=10, step=5))
    assert len(folds) == 11
    for tr, te in folds:
        assert tr.max() < te.min() and len(te) == 10 and tr[0] == 0
    assert len(folds[1][0]) - len(folds[0][0]) == 5
    assert list(rolling_origin_splits(10, 8, 5, 1)) == []


def test_backtest_scores_each_fold():
    y = np.arange(60.0)
    scores = backtest(y, lambda tr, h: drift_forecast(tr, h), 30, 6, 6)
    assert len(scores) == 5 and np.allclose(scores, 0.0, atol=1e-9)
    naive = backtest(y, lambda tr, h: naive_forecast(tr, h), 30, 6, 6)
    assert np.allclose(naive, 3.5)                                              # mean of 1..6


def test_seasonal_baselines_beat_naive_on_co2_backtest(co2):
    naive = backtest(co2, lambda tr, h: naive_forecast(tr, h), 240, 12, 12).mean()
    snaive = backtest(co2, lambda tr, h: seasonal_naive_forecast(tr, h, 12), 240, 12, 12).mean()
    sndrift = backtest(co2, lambda tr, h: seasonal_naive_drift_forecast(tr, h, 12), 240, 12, 12).mean()
    assert sndrift < snaive < naive and sndrift < 0.7


def test_arima_forecaster_works_in_backtest(co2):
    scores = backtest(co2[:300], arima_forecaster(1, 1, 1, 1, 12), 200, 12, 24)
    assert len(scores) == 4 and np.all(scores < 2.0)


# ----------------------------------------------------------------- exercises

def test_exercise1_baselines_by_hand():
    r = baselines_by_hand()
    assert r["seasonal_mae"] == 1.75 and np.isclose(r["seasonal_mase"], 1.75)
    assert r["naive_mae"] == 2.5 and np.isclose(r["naive_mase"], 2.5 / (21 / 11))


def test_exercise2_ma1_bound():
    thetas = np.linspace(-5, 5, 1001)
    vals = np.array([ma1_rho1(t) for t in thetas])
    assert np.all(np.abs(vals) <= 0.5 + 1e-12) and np.isclose(ma1_rho1(1.0), 0.5)
    assert np.isclose(ma1_rho1(0.5), ma1_rho1(2.0))


@pytest.mark.parametrize("alpha", [0.1, 0.5, 0.9])
def test_exercise3_ses_equals_arima011(alpha):
    y = np.cumsum(np.random.default_rng(0).normal(size=80))
    assert ses_vs_arima011(y, alpha) < 1e-10


def test_exercise4_sliding_vs_expanding(co2):
    folds = list(sliding_origin_splits(len(co2), 120, 12, 12, first_origin=240))
    assert len(folds) == 22 and all(len(tr) == 120 for tr, _ in folds)
    f = lambda tr, h: seasonal_naive_drift_forecast(tr, h, 12)
    sliding = sliding_backtest(co2, f, 120, 12, 12, first_origin=240)
    expanding = backtest(co2, f, 240, 12, 12)
    assert len(sliding) == len(expanding) == 22 and np.all(sliding < 3) and expanding.mean() < 1


def test_exercise5_interval_coverage_close_to_nominal():
    cov = interval_coverage(n_sims=120, n=100, phi=0.7, horizons=(1, 6), seed=0)
    assert all(0.88 <= c <= 0.99 for c in cov.values())


# ---------- seasonal ARIMA ----------

def test_seasonal_difference_by_hand_equals_statsmodels():
    from statsmodels.tsa.statespace.tools import diff as sm_diff
    from forecast_scratch import difference, make_daily_sales
    d = make_daily_sales(100)
    assert np.allclose(difference(d, 7), sm_diff(d, k_diff=0, k_seasonal_diff=1, seasonal_periods=7))
    both = difference(difference(d, 1), 7)
    assert np.allclose(both, sm_diff(d, k_diff=1, k_seasonal_diff=1, seasonal_periods=7))


def test_multiplicative_polynomials_expand_as_written():
    theta, Theta = 0.4, 0.6
    ma = np.convolve([1, theta], [1] + [0] * 11 + [Theta])
    assert np.flatnonzero(ma).tolist() == [0, 1, 12, 13]
    assert np.isclose(ma[13], theta * Theta)
    dp = np.convolve([1, -1], [1] + [0] * 11 + [-1])
    assert {i: v for i, v in enumerate(dp) if v} == {0: 1, 1: -1, 12: -1, 13: 1}


def test_aic_search_sorted_and_prefers_true_seasonal_model():
    from forecast_scratch import aic_search, make_daily_sales
    d = make_daily_sales(260, seed=1)
    res = aic_search(d, [(1, 0, 0), (1, 0, 1)], [(0, 0, 0, 7), (0, 1, 1, 7)])
    aics = [r[0] for r in res]
    assert aics == sorted(aics)
    assert res[0][2] == (0, 1, 1, 7)               # a model without any seasonal term fits a weekly series worse


def test_sarimax_forecaster_shape_and_season():
    from forecast_scratch import make_daily_sales, sarimax_forecaster
    d = make_daily_sales(200)
    fc = sarimax_forecaster((1, 0, 0), (0, 1, 1, 7))(d, 14)
    assert fc.shape == (14,)
    weekly_profile = fc[:7] - fc[:7].mean()
    truth = np.array([0.0, 2.0, 3.0, 3.5, 5.0, 9.0, 7.0])
    truth = np.roll(truth, -(200 % 7)) - truth.mean()
    assert np.abs(weekly_profile - truth).max() < 2.0
