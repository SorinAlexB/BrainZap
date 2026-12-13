import numpy as np
import pytest
from scipy import stats
from sklearn.metrics import roc_auc_score
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.duration.survfunc import SurvfuncRight

from survival_scratch import (best_logrank_split, breslow_baseline, counting_process_rows, cox_loglik,
                              cox_loglik_counting, cox_score_test, cv_penalized_cox, exponential_mle,
                              expand_at_event_times, fit_cox, fit_cox_counting, fit_cox_penalized, fit_weibull,
                              harrell_c, kaplan_meier, logrank, logrank_permutation_p, ph_time_interaction_test,
                              predict_survival, risk_groups, simulate_call_centre, simulate_censored_exponential,
                              simulate_clinic)


def censored(a, d):
    return stats.CensoredData(uncensored=a[d == 1], right=a[d == 0])


def test_exponential_mle_and_the_naive_estimates_are_biased():
    rng = np.random.default_rng(0)
    y, d = simulate_censored_exponential(300, 0.1, 0.07, rng)
    assert exponential_mle(y, d) == pytest.approx(d.sum() / y.sum())
    est = np.array([[exponential_mle(*(s := simulate_censored_exponential(200, 0.1, 0.07, rng))),
                     1 / s[0][s[1] == 1].mean(), 1 / s[0].mean()] for _ in range(300)])
    se = est.std(axis=0) / np.sqrt(len(est))
    assert abs(est[:, 0].mean() - 0.1) < 2 * se[0]                 # the censored MLE is unbiased
    assert est[:, 1].mean() - 0.1 > 5 * se[1] and est[:, 2].mean() - 0.1 > 5 * se[2]   # dropping or mislabelling is not


def test_weibull_mle_recovers_parameters():
    rng = np.random.default_rng(1)
    T = 10.0 * rng.weibull(1.5, 3000)
    C = rng.uniform(0, 25, 3000)
    k, s, _ = fit_weibull(np.minimum(T, C), (T <= C).astype(int))
    assert abs(k - 1.5) < 0.1 and abs(s - 10.0) < 0.5


def test_km_matches_ecdf_and_scipy_and_statsmodels():
    rng = np.random.default_rng(2)
    y = rng.exponential(5, 200)
    km = kaplan_meier(y, np.ones(200, int))
    assert np.allclose(km.surv, 1 - np.arange(1, 201) / 200) and np.allclose(km.times, np.sort(y))
    d = simulate_clinic(400, rng)
    km = kaplan_meier(d["y"], d["delta"])
    ref = stats.ecdf(censored(d["y"], d["delta"])).sf.evaluate(km.times)
    assert np.allclose(km.surv, ref)
    sm_ = SurvfuncRight(d["y"], d["delta"])
    keep = np.isin(sm_.surv_times, km.times)
    assert np.allclose(km.se[:-1], sm_.surv_prob_se[keep][:-1])      # Greenwood
    assert km.at(0.0)[0] == 1.0 and 0 < km.median() < np.inf


def test_logrank_matches_scipy_and_permutation():
    rng = np.random.default_rng(3)
    d = simulate_clinic(300, rng)
    g = d["sex"]
    z, chi2, p = logrank(d["y"], d["delta"], g)
    ref = stats.logrank(censored(d["y"][g == 1], d["delta"][g == 1]), censored(d["y"][g == 0], d["delta"][g == 0]))
    assert z == pytest.approx(ref.statistic, rel=1e-8) and p == pytest.approx(ref.pvalue, rel=1e-6)
    assert abs(logrank_permutation_p(d["y"], d["delta"], g, 999, rng) - p) < 0.02


def small_cox_data(n=300, seed=4):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 3))
    T = rng.exponential(1 / np.exp(X @ np.array([0.5, -0.3, 0.0])))
    C = rng.exponential(1.5, n)
    return X, np.minimum(T, C), (T <= C).astype(int)


def test_cox_gradient_and_hessian_match_finite_differences():
    X, y, d = small_cox_data()
    b = np.array([0.2, -0.1, 0.3])
    ll, g, H = cox_loglik(b, X, y, d, grad=True, hess=True)
    eps = 1e-6
    num_g = np.array([(cox_loglik(b + eps * e, X, y, d) - cox_loglik(b - eps * e, X, y, d)) / (2 * eps) for e in np.eye(3)])
    num_H = np.array([(cox_loglik(b + eps * e, X, y, d, grad=True)[1] - cox_loglik(b - eps * e, X, y, d, grad=True)[1]) / (2 * eps)
                      for e in np.eye(3)])
    assert np.allclose(g, num_g, atol=1e-5) and np.allclose(H, num_H, atol=1e-4)


def test_cox_recovers_truth_and_matches_statsmodels_with_ties():
    rng = np.random.default_rng(5)
    X = rng.standard_normal((2000, 2))
    beta = np.array([0.6, -0.4])
    T = rng.exponential(1 / np.exp(X @ beta))
    C = rng.exponential(2.0, 2000)
    y, d = np.minimum(T, C), (T <= C).astype(int)
    fit = fit_cox(X, y, d)
    assert np.all(np.abs(fit.beta - beta) < 3 * fit.se)
    assert fit.lr_stat > 0 and fit.n_iter < 10
    yt = np.ceil(y * 4) / 4                                        # heavy ties
    ours, ref = fit_cox(X, yt, d), PHReg(yt, X, status=d, ties="breslow").fit()
    assert np.allclose(ours.beta, ref.params, atol=1e-6) and np.allclose(ours.se, ref.bse, atol=1e-6)


def test_score_test_equals_logrank_and_baseline_survival_is_valid():
    d = simulate_clinic(400, np.random.default_rng(6))
    assert cox_score_test(d["sex"].astype(float), d["y"], d["delta"]) == pytest.approx(logrank(d["y"], d["delta"], d["sex"])[1], rel=1e-8)
    X = np.column_stack([d["stage"], d["age"] - 60, d["treat"]]).astype(float)
    fit = fit_cox(X, d["y"], d["delta"])
    times, H0 = breslow_baseline(fit.beta, X, d["y"], d["delta"])
    grid = np.linspace(0, 60, 61)
    S = predict_survival(fit.beta, times, H0, X[0], grid)
    assert np.all(np.diff(H0) >= 0) and np.all(np.diff(S) <= 1e-12) and S[0] == 1.0 and np.all((S >= 0) & (S <= 1))
    S_hi = predict_survival(fit.beta, times, H0, np.array([2.0, 0.0, 0.0]), grid)
    S_lo = predict_survival(fit.beta, times, H0, np.array([0.0, 0.0, 0.0]), grid)
    assert np.all(S_hi <= S_lo + 1e-12)                            # higher stage never survives better


def test_confounder_disappears_after_adjustment():
    d = simulate_clinic(500, np.random.default_rng(0))
    crude = fit_cox(d["sex"].astype(float), d["y"], d["delta"])
    adj = fit_cox(np.column_stack([d["sex"], d["stage"]]).astype(float), d["y"], d["delta"])
    assert crude.p[0] < 0.01 < 0.3 < adj.p[0]


def test_lasso_ridge_and_cv():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((300, 20))
    bt = np.zeros(20)
    bt[:3] = [0.8, -0.6, 0.5]
    T = -np.log(rng.uniform(size=300)) * np.exp(-X @ bt) * 10
    C = rng.exponential(25, 300)
    y, d = np.minimum(T, C), (T <= C).astype(int)
    b = fit_cox_penalized(X, y, d, 0.1)
    assert np.all(b[3:] == 0) and np.all(b[:3] != 0)
    ridge = fit_cox_penalized(X, y, d, 1e-7, alpha=0.0, max_iter=3000)
    assert np.allclose(ridge, fit_cox(X, y, d).beta, atol=1e-4)
    lams = np.geomspace(0.3, 0.002, 12)
    scores = cv_penalized_cox(X, y, d, lams, 5, np.random.default_rng(0))
    assert scores.argmax() not in (0,) and scores.max() > scores[0]


def test_harrell_c_properties():
    rng = np.random.default_rng(7)
    t = rng.exponential(1, 800)
    e = rng.integers(0, 2, 800)
    assert abs(harrell_c(t, e, rng.standard_normal(800)) - 0.5) < 0.03
    assert harrell_c(t, np.ones(800, int), -t) == 1.0              # earlier failure, higher risk, no censoring
    tau = np.median(t)
    label = (t <= tau).astype(int)
    risk = -t + 0.5 * rng.standard_normal(800)
    assert harrell_c(np.where(label == 1, 0.0, 1.0), label, risk) == pytest.approx(roc_auc_score(label, risk))


def test_counting_process_layout_and_time_interaction():
    subs = [dict(id=1, time=10.0, event=1, x0=0.0, changes=[(4.0, 1.0)]), dict(id=2, time=7.0, event=0, x0=1.0, changes=[])]
    ids, start, stop, event, x = counting_process_rows(subs)
    assert ids.tolist() == [1, 1, 2] and start.tolist() == [0, 4, 0] and stop.tolist() == [4, 10, 7]
    assert event.tolist() == [0, 1, 0] and x.tolist() == [0, 1, 1]
    X, y, d = small_cox_data(200, 8)
    f = fit_cox(X[:, :1], y, d)
    b, se, ll = fit_cox_counting(X[:, :1], np.zeros(len(y)), y, d)
    assert b[0] == pytest.approx(f.beta[0], abs=1e-7) and ll == pytest.approx(f.loglik, abs=1e-7)
    rng = np.random.default_rng(9)
    g, yy = rng.integers(0, 2, 40).astype(float), rng.exponential(1, 40)
    dd = (rng.uniform(size=40) < 0.7).astype(int)
    Xr, st, sp, ev = expand_at_event_times(g, yy, dd)
    b2, se2, _ = fit_cox_counting(Xr, st, sp, ev)
    b_, c_, sb, sc, _ = ph_time_interaction_test(g, yy, dd)
    assert np.allclose(b2, [b_, c_], atol=1e-6)


def test_ph_check_detects_violation_and_not_a_valid_model():
    rng = np.random.default_rng(3)
    n = 600
    g = rng.integers(0, 2, n)
    T = 10 * rng.weibull(np.where(g == 1, 0.7, 1.8))
    C = rng.uniform(5, 30, n)
    y, d = np.minimum(T, C), (T <= C).astype(int)
    assert ph_time_interaction_test(g.astype(float), y, d)[4] < 1e-6
    T2 = 10 * (-np.log(rng.uniform(size=n)) * np.exp(-0.7 * g)) ** (1 / 1.5)
    assert ph_time_interaction_test(g.astype(float), np.minimum(T2, C), (T2 <= C).astype(int))[4] > 0.05


def test_survival_tree_split_finds_planted_cut():
    rng = np.random.default_rng(10)
    x = rng.uniform(0, 10, 500)
    T = np.where(x <= 6.2, rng.exponential(8, 500), rng.exponential(3, 500))
    C = rng.exponential(20, 500)
    cut, chi2 = best_logrank_split(x, np.minimum(T, C), (T <= C).astype(int))
    assert abs(cut - 6.2) < 0.6 and chi2 > 50


def test_call_centre_simulation_recovers_coefficients_and_km():
    data, X, beta, (k, s) = simulate_call_centre(1500, np.random.default_rng(2))
    fit = fit_cox(X, data["y"], data["delta"])
    assert np.all(np.abs(fit.beta - beta) < 3 * fit.se)
    times, H0 = breslow_baseline(fit.beta, X, data["y"], data["delta"])
    km = kaplan_meier(data["y"], data["delta"])
    S_model = np.mean([predict_survival(fit.beta, times, H0, x, [km.median()])[0] for x in X])
    assert abs(S_model - 0.5) < 0.05
    assert risk_groups(np.arange(9.0), 3).tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2]
