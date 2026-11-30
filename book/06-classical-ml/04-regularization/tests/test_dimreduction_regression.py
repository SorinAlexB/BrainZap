import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dimreduction_regression import (criteria_choice, cv_mse_by_m, lasso_noise_features_mse, low_rank_data,
                                     low_variance_signal_data, noise_feature_experiment, one_se_choice,
                                     pcr_fit, pcr_predict, pls1_fit, pls1_predict, pls1_scores)


def test_pcr_with_all_components_equals_ols():
    X, y = low_rank_data(seed=1)
    ols = LinearRegression().fit(X, y).predict(X)
    assert np.allclose(pcr_predict(pcr_fit(X, y, X.shape[1]), X), ols, atol=1e-9)


@pytest.mark.parametrize("M", [1, 2, 4])
def test_pcr_matches_sklearn_pipeline(M):
    X, y = low_rank_data(seed=2)
    ref = make_pipeline(StandardScaler(), PCA(M), LinearRegression()).fit(X, y)
    Xn = low_rank_data(n=50, seed=7)[0]
    assert np.allclose(pcr_predict(pcr_fit(X, y, M), Xn), ref.predict(Xn), atol=1e-8)


@pytest.mark.parametrize("M", [1, 2, 3, 5])
def test_pls_matches_sklearn_plsregression(M):
    X, y = low_variance_signal_data(seed=3)
    ref = PLSRegression(M, scale=True).fit(X, y)
    Xn = low_variance_signal_data(n=60, seed=8)[0]
    assert np.allclose(pls1_predict(pls1_fit(X, y, M), Xn), ref.predict(Xn).ravel(), atol=1e-8)


def test_pls_scores_are_orthogonal_and_full_m_equals_ols():
    X, y = low_rank_data(seed=4)
    mod = pls1_fit(X, y, X.shape[1])
    Z = pls1_scores(mod, X)
    G = Z.T @ Z
    assert np.allclose(G - np.diag(np.diag(G)), 0, atol=1e-8)
    assert np.allclose(pls1_predict(mod, X), LinearRegression().fit(X, y).predict(X), atol=1e-8)


def test_pls_one_component_beats_pcr_when_signal_is_in_a_quiet_direction():
    X, y = low_variance_signal_data(seed=0)
    Xt, yt = low_variance_signal_data(n=2000, seed=9)
    pcr1 = np.mean((yt - pcr_predict(pcr_fit(X, y, 1), Xt)) ** 2)
    pls1 = np.mean((yt - pls1_predict(pls1_fit(X, y, 1), Xt)) ** 2)
    assert pls1 < pcr1 / 2


def test_cv_with_one_se_rule_picks_fewer_than_all_components_on_low_rank_data():
    X, y = low_rank_data(seed=0)
    ms = list(range(1, 11))
    mean, se = cv_mse_by_m(pcr_fit, pcr_predict, X, y, ms)
    assert one_se_choice(ms, mean, se) < 10
    assert mean[0] > mean[3]


def test_one_se_rule_prefers_smaller_model_within_a_standard_error():
    assert one_se_choice([1, 2, 3, 4], np.array([5.0, 1.2, 1.0, 1.05]), np.array([0.3, 0.3, 0.3, 0.3])) == 2


def test_training_r2_reaches_one_at_p_equal_n_minus_one_while_test_mse_explodes():
    r = noise_feature_experiment([1, 5, 19], n=20, n_sims=60)
    assert np.isclose(r["r2"][-1], 1.0)
    assert r["train_mse"][-1] < 1e-20 or np.isclose(r["train_mse"][-1], 0, atol=1e-18)
    assert r["r2"][0] < r["r2"][1] < r["r2"][2]
    assert r["test_mse"][2] > 10 * r["test_mse"][0]


def test_selection_criteria_overselect_when_df_is_tiny():
    c = criteria_choice(n_sims=200)
    assert np.mean(c["picks"]["adj_r2"] >= 10) > 0.6
    assert np.median(c["sigma2_full"]) < 0.8       # truth is 1


def test_lasso_test_error_rises_with_total_number_of_features():
    small, big = lasso_noise_features_mse(20, n_sims=3), lasso_noise_features_mse(2000, n_sims=3)
    assert big[0] > small[0]
    assert big[1] > small[1] and big[2] < small[2]      # more noise picked, real weights shrunk harder
