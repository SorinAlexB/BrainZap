import numpy as np
import statsmodels.api as sm

from logit_inference import (aic, coef_covariance, deviance, fit_irls, irls_step, likelihood_ratio_test,
                             mcfadden_r2, null_deviance, odds_ratio_table)
from logreg_scratch import fit_newton, gradient, hessian


def data(seed=0, n=300):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    p = 1 / (1 + np.exp(-(0.3 + 1.0 * X[:, 0] - 0.7 * X[:, 1])))
    return X, (rng.uniform(size=n) < p).astype(float)


def test_loglik_matches_statsmodels():
    X, y = data()
    th, _ = fit_newton(X, y, C=np.inf)
    fit = sm.Logit(y, sm.add_constant(X)).fit(disp=0)
    assert np.isclose(-deviance(X, y, th) / 2, fit.llf)
    assert np.isclose(null_deviance(y), -2 * fit.llnull)


def test_lrt_matches_statsmodels():
    X, y = data(1)
    th, _ = fit_newton(X, y, C=np.inf)
    fit = sm.Logit(y, sm.add_constant(X)).fit(disp=0)
    stat, p = likelihood_ratio_test(null_deviance(y), deviance(X, y, th), 3)
    assert np.isclose(stat, fit.llr) and np.isclose(p, fit.llr_pvalue)


def test_odds_ratio_interval_matches_statsmodels():
    X, y = data(2)
    th, _ = fit_newton(X, y, C=np.inf)
    fit = sm.Logit(y, sm.add_constant(X)).fit(disp=0)
    tab = odds_ratio_table(X, y, th)
    assert np.allclose(tab[:, 0], np.exp(fit.params))
    assert np.allclose(np.log(tab[:, 1:]), fit.conf_int(), atol=1e-6)


def test_aic_and_mcfadden():
    X, y = data(3)
    th, _ = fit_newton(X, y, C=np.inf)
    fit = sm.Logit(y, sm.add_constant(X)).fit(disp=0)
    assert np.isclose(aic(deviance(X, y, th), 4), fit.aic)
    assert np.isclose(mcfadden_r2(deviance(X, y, th), null_deviance(y)), fit.prsquared)


def test_irls_step_equals_newton_step():
    X, y = data(4)
    th = np.array([0.1, 0.5, -0.2, 0.0])
    newton = th - np.linalg.solve(hessian(th, X, y, np.inf), gradient(th, X, y, np.inf))
    assert np.allclose(irls_step(X, y, th), newton)


def test_irls_converges_to_mle():
    X, y = data(5)
    th, _ = fit_newton(X, y, C=np.inf)
    assert np.allclose(fit_irls(X, y), th, atol=1e-8)


def test_noise_feature_lrt_is_not_significant_and_signal_is():
    X, y = data(6, 600)
    full, _ = fit_newton(X, y, C=np.inf)
    no_noise, _ = fit_newton(X[:, :2], y, C=np.inf)
    no_signal, _ = fit_newton(X[:, 1:], y, C=np.inf)
    _, p_noise = likelihood_ratio_test(deviance(X[:, :2], y, no_noise), deviance(X, y, full), 1)
    _, p_signal = likelihood_ratio_test(deviance(X[:, 1:], y, no_signal), deviance(X, y, full), 1)
    assert p_noise > 0.05 and p_signal < 1e-6
