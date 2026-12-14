import numpy as np
import pytest
import statsmodels.api as sm
from sklearn.datasets import load_diabetes
from statsmodels.stats.outliers_influence import variance_inflation_factor

from regression_inference import add_intercept, mean_and_prediction_interval, ols, robust_se, vif
from regression_inference_solutions import hc3_se, nested_f_test, pairs_bootstrap_se, slope_se_simple

rng = np.random.default_rng(5)
X_raw = rng.normal(size=(60, 3))
y_sim = 0.5 + X_raw @ np.array([1.0, 0.0, -2.0]) + rng.normal(0, 1.5, size=60)
X_sim = add_intercept(X_raw)


def test_ols_matches_statsmodels():
    ours, ref = ols(X_sim, y_sim), sm.OLS(y_sim, X_sim).fit()
    assert np.allclose(ours.coef, ref.params)
    assert np.allclose(ours.se, ref.bse)
    assert np.allclose(ours.t, ref.tvalues)
    assert np.allclose(ours.p, ref.pvalues)
    assert np.allclose(np.column_stack([ours.ci_low, ours.ci_high]), ref.conf_int())
    assert (ours.r2, ours.adj_r2, ours.f_stat, ours.f_p, ours.sigma2) == pytest.approx(
        (ref.rsquared, ref.rsquared_adj, ref.fvalue, ref.f_pvalue, ref.scale))


def test_f_equals_t_squared_with_one_predictor_and_errors():
    x = rng.uniform(0, 5, 25)
    res = ols(add_intercept(x), 3 * x + rng.normal(size=25))
    assert res.f_stat == pytest.approx(res.t[1] ** 2)
    with pytest.raises(ValueError):
        ols(np.ones((2, 2)), np.ones(2))


def test_robust_se_matches_statsmodels():
    res = ols(X_sim, y_sim)
    for kind in ("HC0", "HC1"):
        assert np.allclose(robust_se(X_sim, res.resid, kind), sm.OLS(y_sim, X_sim).fit(cov_type=kind).bse)
    with pytest.raises(ValueError):
        robust_se(X_sim, res.resid, "HC9")


def test_vif_matches_statsmodels_and_detects_collinearity():
    Z = rng.normal(size=(200, 3))
    Z[:, 2] = Z[:, 0] + 0.1 * rng.normal(size=200)
    ours = vif(Z)
    ref = [variance_inflation_factor(add_intercept(Z), j) for j in range(1, 4)]
    assert np.allclose(ours, ref)
    assert ours[0] > 50 and ours[1] < 1.2


def test_intervals_match_statsmodels_and_prediction_is_wider():
    res = ols(X_sim, y_sim)
    x0 = np.array([1.0, 0.3, -0.2, 1.0])
    fit, mci, pi = mean_and_prediction_interval(res, x0)
    frame = sm.OLS(y_sim, X_sim).fit().get_prediction(x0[None, :]).summary_frame(alpha=0.05)
    assert (fit, *mci, *pi) == pytest.approx(tuple(frame[["mean", "mean_ci_lower", "mean_ci_upper",
                                                          "obs_ci_lower", "obs_ci_upper"]].iloc[0]))
    assert pi[1] - pi[0] > mci[1] - mci[0]


def test_classical_se_matches_sampling_spread():
    x = rng.uniform(0, 10, 40)
    X = add_intercept(x)
    slopes = [ols(X, 1 + 2 * x + rng.normal(0, 3, 40)).coef[1] for _ in range(3000)]
    assert np.std(slopes) == pytest.approx(3 / np.sqrt(((x - x.mean()) ** 2).sum()), rel=0.05)


def test_slope_se_simple():
    x = rng.uniform(0, 5, 30)
    y = 2 - x + rng.normal(size=30)
    assert slope_se_simple(x, y) == pytest.approx(ols(add_intercept(x), y).se[1])


def test_hc3_matches_statsmodels():
    x = rng.uniform(0, 10, 50)
    y = 1 + 2 * x + rng.normal(size=50) * x
    X = add_intercept(x)
    assert np.allclose(hc3_se(X, y), sm.OLS(y, X).fit(cov_type="HC3").bse)


def test_nested_f_test_matches_statsmodels_on_diabetes():
    d = load_diabetes(scaled=False)
    X = add_intercept(d.data)
    keep = [0, 1, 2, 3, 4, 9, 10]          # intercept, age, sex, bmi, bp, s5, s6 (drop s1-s4)
    F, q, dfd, p = nested_f_test(X, X[:, keep], d.target)
    full, red = sm.OLS(d.target, X).fit(), sm.OLS(d.target, X[:, keep]).fit()
    F_ref, p_ref, q_ref = full.compare_f_test(red)
    assert (F, p, q) == pytest.approx((F_ref, p_ref, q_ref))
    assert q == 4 and dfd == 431 and p < 0.01
    assert all(ols(X, d.target).p[5:9] > 0.05)       # none of s1..s4 is individually significant


def test_pairs_bootstrap_close_to_robust_se():
    x = rng.uniform(0, 10, 200)
    y = 1 + 2 * x + rng.normal(size=200) * 0.5 * x
    X = add_intercept(x)
    boot = pairs_bootstrap_se(X, y, n_boot=1500)
    hc = robust_se(X, ols(X, y).resid, "HC1")
    assert boot[1] == pytest.approx(hc[1], rel=0.12)
