import numpy as np
import statsmodels.api as sm

from poisson_glm import (binned_variance_check, pearson_dispersion, poisson_irls, quasi_poisson_se,
                         rental_design, simulate_rentals, sum_coding)


def test_sum_coding_rows_and_zero_sum_effects():
    S = sum_coding([0, 1, 2, 2], 3)
    assert S.tolist() == [[1, 0], [0, 1], [-1, -1], [-1, -1]]
    beta = np.array([0.4, -0.1])
    effects = np.array([beta[0], beta[1], -beta.sum()])
    assert abs(effects.sum()) < 1e-12


def test_irls_matches_statsmodels_poisson():
    d = simulate_rentals(3000, seed=1)
    X = rental_design(d)
    fit = poisson_irls(X, d["y"])
    ref = sm.GLM(d["y"], X, family=sm.families.Poisson()).fit()
    assert np.allclose(fit.coef, ref.params, atol=1e-6)
    assert np.allclose(fit.se, ref.bse, atol=1e-6)
    assert abs(fit.deviance - ref.deviance) < 1e-6


def test_irls_with_offset_matches_statsmodels():
    rng = np.random.default_rng(0)
    n = 2000
    x = rng.normal(size=n)
    expo = rng.uniform(1, 24, n)
    y = rng.poisson(expo * np.exp(-1.0 + 0.5 * x))
    X = np.column_stack([np.ones(n), x])
    fit = poisson_irls(X, y, offset=np.log(expo))
    ref = sm.GLM(y, X, family=sm.families.Poisson(), offset=np.log(expo)).fit()
    assert np.allclose(fit.coef, ref.params, atol=1e-6)
    assert abs(fit.coef[1] - 0.5) < 3 * fit.se[1]


def test_ols_predicts_negative_counts_poisson_never():
    d = simulate_rentals(4000, seed=7)
    X = rental_design(d)
    ols_pred = X @ np.linalg.lstsq(X, d["y"], rcond=None)[0]
    assert (ols_pred < 0).sum() >= 1
    assert (poisson_irls(X, d["y"]).mu > 0).all()


def test_dispersion_poisson_vs_negative_binomial():
    dp = simulate_rentals(8000, seed=7)
    dn = simulate_rentals(8000, seed=7, nb_size=2.0)
    X = rental_design(dp)
    disp_p = pearson_dispersion(dp["y"], poisson_irls(X, dp["y"]).mu, X.shape[1])
    disp_n = pearson_dispersion(dn["y"], poisson_irls(X, dn["y"]).mu, X.shape[1])
    assert 0.9 < disp_p < 1.1
    assert disp_n > 1.5


def test_quasi_poisson_se_equals_scaled_poisson_se_and_statsmodels():
    dn = simulate_rentals(5000, seed=3, nb_size=2.0)
    X = rental_design(dn)
    fit = poisson_irls(X, dn["y"])
    disp = pearson_dispersion(dn["y"], fit.mu, X.shape[1])
    assert np.allclose(quasi_poisson_se(fit, dn["y"]), fit.se * np.sqrt(disp))
    ref = sm.GLM(dn["y"], X, family=sm.families.Poisson()).fit(scale="X2")
    assert np.allclose(quasi_poisson_se(fit, dn["y"]), ref.bse, rtol=1e-6)


def test_variance_equals_mean_for_poisson_but_not_negative_binomial():
    dp = simulate_rentals(8000, seed=7)
    X = rental_design(dp)
    tab = binned_variance_check(poisson_irls(X, dp["y"]).mu, dp["y"])
    assert np.all(np.abs(tab[:, 1] / tab[:, 0] - 1) < 0.15)
    dn = simulate_rentals(8000, seed=7, nb_size=2.0)
    tab_n = binned_variance_check(poisson_irls(X, dn["y"]).mu, dn["y"])
    assert tab_n[-1, 1] / tab_n[-1, 0] > 5
