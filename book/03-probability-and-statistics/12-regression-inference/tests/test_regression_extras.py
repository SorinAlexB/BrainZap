import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from interaction_ols import factor_by_numeric_design, group_slopes, interaction_design
from model_selection_ols import (aic_ols, aicc_ols, all_subsets, backward_stepwise, bic_ols,
                                 cp_ols, forward_stepwise)
from regression_bootstrap import (bootstrap_coef_ci, bootstrap_prediction_interval,
                                  bootstrap_prediction_interval_local)
from regression_inference import add_intercept, mean_and_prediction_interval, ols


def sparse_data(seed=1, n=200, p=10):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    y = 1.0 + 3.0 * X[:, 0] - 2.0 * X[:, 3] + 1.5 * X[:, 7] + rng.normal(0, 1, n)
    return X, y


def test_aic_matches_statsmodels_up_to_constant():
    X, y = sparse_data()
    fit = sm.OLS(y, sm.add_constant(X[:, [0, 3]])).fit()
    n, p = len(y), 3
    rss = float(fit.ssr)
    const = n * np.log(2 * np.pi) + n
    assert abs(fit.aic - (aic_ols(rss, n, p) + const)) < 1e-8
    assert abs(fit.bic - (bic_ols(rss, n, p) + const)) < 1e-8


def test_aicc_exceeds_aic_and_cp_is_p_for_the_full_model():
    X, y = sparse_data()
    n = len(y)
    full = sm.OLS(y, sm.add_constant(X)).fit()
    assert aicc_ols(full.ssr, n, 11) > aic_ols(full.ssr, n, 11)
    s2 = full.ssr / (n - 11)
    assert abs(cp_ols(full.ssr, n, 11, s2) - 11) < 1e-9


def test_r2_always_rises_but_bic_penalises_noise():
    X, y = sparse_data()
    small = sm.OLS(y, sm.add_constant(X[:, [0, 3, 7]])).fit()
    big = sm.OLS(y, sm.add_constant(X)).fit()
    assert big.rsquared > small.rsquared
    assert bic_ols(big.ssr, 200, 11) > bic_ols(small.ssr, 200, 4)


def test_forward_stepwise_and_all_subsets_recover_the_truth():
    X, y = sparse_data()
    chosen, path = forward_stepwise(X, y, "bic")
    assert sorted(chosen) == [0, 3, 7]
    assert all(b < a for a, b in zip(path, path[1:]))
    best, _, tried = all_subsets(X, y, "bic")
    assert sorted(best) == [0, 3, 7] and tried == 2 ** 10
    assert backward_stepwise(X, y, "bic") == [0, 3, 7]


def test_stepwise_on_noise_keeps_something_under_aic():
    rng = np.random.default_rng(1)
    X, y = rng.normal(size=(100, 20)), rng.normal(size=100)
    assert len(forward_stepwise(X, y, "aic")[0]) >= 1
    assert len(forward_stepwise(X, y, "bic")[0]) <= len(forward_stepwise(X, y, "aic")[0])


def test_interaction_recovered_and_centering_keeps_it():
    rng = np.random.default_rng(0)
    x1, x2 = rng.normal(2, 1, 4000), rng.normal(-1, 1, 4000)
    y = 1 + 2 * x1 + 3 * x2 + 1.5 * x1 * x2 + rng.normal(0, 1, 4000)
    raw = ols(interaction_design(x1, x2), y).coef
    cen = ols(interaction_design(x1, x2, center=True), y).coef
    assert abs(raw[3] - 1.5) < 0.05
    assert abs(raw[3] - cen[3]) < 1e-8
    assert abs(raw[1] - cen[1]) > 1.0
    # slope of x1 when x2 = 0 is beta_1; centred, it is the slope at mean x2
    assert abs(cen[1] - (raw[1] + raw[3] * x2.mean())) < 1e-8


def test_group_slopes_equal_separate_fits():
    rng = np.random.default_rng(2)
    n = 600
    g = rng.choice(["a", "b", "c"], n)
    x = rng.normal(size=n)
    slope = {"a": 1.0, "b": 2.5, "c": -0.5}
    y = np.array([slope[k] for k in g]) * x + (g == "b") * 1.0 + rng.normal(0, 0.5, n)
    D, names = factor_by_numeric_design(x, g)
    coef = ols(D, y).coef
    sl = group_slopes(coef, names)
    sep = {k: np.polyfit(x[g == k], y[g == k], 1)[0] for k in "abc"}
    assert abs(sl["baseline"] - sep["a"]) < 1e-8
    assert abs(sl["b"] - sep["b"]) < 1e-8 and abs(sl["c"] - sep["c"]) < 1e-8
    df = pd.DataFrame({"x": x, "g": g, "y": y})
    ref = smf.ols("y ~ x * C(g)", df).fit()
    assert np.allclose(sorted(ref.params.values), sorted(coef))


def _line_data(seed, n=100, hetero=False):
    rng = np.random.default_rng(seed)
    x = rng.uniform(1, 10, n)
    sd = 0.3 * x if hetero else np.full(n, 1.5)
    y = 2 + 1.5 * x + rng.normal(0, 1, n) * sd
    return x, y


def test_bootstrap_coef_ci_close_to_t_interval():
    x, y = _line_data(0)
    X = add_intercept(x)
    res = ols(X, y)
    _, lo, hi = bootstrap_coef_ci(X, y, n_boot=1500, seed=0)
    assert abs((hi[1] - lo[1]) / (res.ci_high[1] - res.ci_low[1]) - 1) < 0.15


def test_bootstrap_pi_agrees_with_analytic_when_homoscedastic():
    x, y = _line_data(1, n=150)
    X = add_intercept(x)
    x0 = np.array([1.0, 5.0])
    a_lo, a_hi = mean_and_prediction_interval(ols(X, y), x0)[2]
    b_lo, b_hi = bootstrap_prediction_interval(X, y, x0, n_boot=3000, seed=0)
    assert abs((b_hi - b_lo) / (a_hi - a_lo) - 1) < 0.10


def test_local_bootstrap_pi_covers_under_heteroscedasticity_where_analytic_does_not():
    reps, x_new = 150, 9.0
    hit_a = hit_l = 0
    for r in range(reps):
        x, y = _line_data(r, hetero=True)
        X = add_intercept(x)
        x0 = np.array([1.0, x_new])
        y_new = 2 + 1.5 * x_new + np.random.default_rng(10_000 + r).normal() * 0.3 * x_new
        lo, hi = mean_and_prediction_interval(ols(X, y), x0)[2]
        hit_a += lo <= y_new <= hi
        lo, hi = bootstrap_prediction_interval_local(X, y, x0, k=20, n_boot=200, seed=r)
        hit_l += lo <= y_new <= hi
    assert hit_a / reps < 0.90
    assert hit_l / reps > 0.90


def test_extrapolation_goes_negative_and_intervals_stay_narrow():
    rng = np.random.default_rng(0)
    x = rng.uniform(1, 5, 40)
    y = x ** 2 + rng.normal(0, 1, 40)            # truth is 0 at x = 0 and 400 at x = 20
    res = ols(add_intercept(x), y)
    fit0, _, pi0 = mean_and_prediction_interval(res, np.array([1.0, 0.0]))
    fit20, _, pi20 = mean_and_prediction_interval(res, np.array([1.0, 20.0]))
    assert fit0 < 0 and pi0[1] < 0                # a negative value, interval excludes the truth 0
    assert fit20 < 150 and pi20[1] < 400          # interval far below the truth
    assert pi20[1] - pi20[0] < 0.25 * 400
