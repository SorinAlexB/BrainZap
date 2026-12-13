import numpy as np
import pytest
from scipy.stats import chi2
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import IsolationForest as SkIF
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.neighbors import LocalOutlierFactor as SkLOF
from sklearn.preprocessing import StandardScaler

from anomaly_scratch import (IsolationForest, LocalOutlierFactor, average_path_length,
                             average_precision, iqr_score, mahalanobis_scores,
                             make_two_density_data, precision_at_k, precision_recall_points,
                             robust_zscore, roc_auc, zscore)
from anomaly_solutions import (extreme_sample, false_alarm_threshold, group_anomaly_lof,
                               isolation_score, max_zscore_bound, whitened_squared_norm)


@pytest.fixture(scope="module")
def two_density():
    return make_two_density_data(seed=0)


def test_zscore_and_robust_zscore_known_values():
    x = np.array([1.0, 2.0, 3.0, 4.0, 100.0])
    z = zscore(x)
    assert np.isclose(z[0], abs(1 - x.mean()) / x.std())
    m = robust_zscore(x)
    assert np.isclose(m[4], 97.0 / (1.4826 * 1.0))      # median 3, MAD = median(2,1,0,1,97) = 1


def test_mad_constant_makes_it_consistent_for_normal_data():
    x = np.random.default_rng(0).normal(0, 3.0, 200_000)
    mad = np.median(np.abs(x - np.median(x)))
    assert abs(1.4826 * mad - 3.0) < 0.03


def test_iqr_score_zero_inside_fences_and_scaled_outside():
    x = np.r_[np.arange(1.0, 101.0), 400.0]
    s = iqr_score(x)
    assert np.all(s[:100] == 0) and s[100] > 0
    q1, q3 = np.percentile(x, [25, 75])
    assert np.isclose(s[100], (400 - q3 - 1.5 * (q3 - q1)) / (q3 - q1))


def test_masking_example_from_chapter():
    x = np.array([9.8, 10.1, 10.0, 9.9, 10.2, 10.0, 10.1, 9.9, 25.0, 30.0])
    assert not np.any(zscore(x) > 3)
    assert np.flatnonzero(robust_zscore(x) > 3.5).tolist() == [8, 9]
    assert np.flatnonzero(iqr_score(x) > 0).tolist() == [8, 9]


def test_mahalanobis_matches_definition_and_chi_square_calibration():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(3, 3))
    G = rng.normal(size=(20000, 3)) @ A
    d2 = mahalanobis_scores(G)
    S_inv = np.linalg.inv(np.cov(G, rowvar=False))
    d = G[7] - G.mean(0)
    assert np.isclose(d2[7], d @ S_inv @ d)
    assert abs(np.mean(d2 > chi2.ppf(0.99, 3)) - 0.01) < 0.004


def test_mahalanobis_handles_singular_covariance():
    X = np.random.default_rng(2).normal(size=(50, 2))
    X = np.c_[X, X[:, 0] + X[:, 1]]                      # third column is a linear combination
    assert np.all(np.isfinite(mahalanobis_scores(X)))


def test_average_path_length_values():
    assert np.allclose(average_path_length(np.array([1, 2, 3])), [0.0, 1.0, 2 * (np.log(2) + 0.5772156649015329) - 4 / 3])
    assert abs(float(average_path_length(256)) - 10.2448) < 1e-3
    # c(n) approximates twice the harmonic number minus 2 (n-1)/n
    H = np.sum(1.0 / np.arange(1, 255))
    assert abs(float(average_path_length(256)) - (2 * H - 2 * 255 / 256)) < 0.01


def test_isolation_forest_scores_in_unit_interval_and_find_obvious_outlier():
    rng = np.random.default_rng(3)
    X = np.vstack([rng.normal(size=(300, 2)), [[8.0, 8.0]]])
    f = IsolationForest(100, 128, seed=0).fit(X)
    s = f.score_samples(X)
    assert np.all((s > 0) & (s < 1))
    assert np.argmax(s) == 300
    assert f.mean_path_length(X[300:]).item() < f.mean_path_length(X[:300]).mean()


def test_isolation_forest_reproducible_and_handles_constant_features():
    X = np.c_[np.random.default_rng(4).normal(size=(60, 2)), np.ones(60)]
    a = IsolationForest(20, 32, seed=1).fit(X).score_samples(X)
    b = IsolationForest(20, 32, seed=1).fit(X).score_samples(X)
    assert np.array_equal(a, b)
    assert np.all(np.isfinite(IsolationForest(5, 8, seed=0).fit(np.ones((20, 3))).score_samples(np.ones((3, 3)))))


def test_isolation_forest_agrees_with_sklearn_in_ranking(two_density):
    X, y = two_density
    ours = IsolationForest(100, 256, 0).fit(X).score_samples(X)
    sk = -SkIF(n_estimators=100, max_samples=256, random_state=0).fit(X).score_samples(X)
    assert np.corrcoef(ours, sk)[0, 1] > 0.95
    assert abs(roc_auc(y, ours) - roc_auc_score(y, sk)) < 0.03


def test_lof_matches_sklearn_exactly(two_density):
    X, _ = two_density
    for k in [5, 20]:
        ours = LocalOutlierFactor(k).fit(X)
        sk = SkLOF(n_neighbors=k).fit(X)
        assert np.allclose(ours.lof_, -sk.negative_outlier_factor_, atol=1e-8)


def test_lof_novelty_matches_sklearn(two_density):
    X, _ = two_density
    ours = LocalOutlierFactor(15).fit(X[:500]).score_new(X[500:])
    sk = -SkLOF(n_neighbors=15, novelty=True).fit(X[:500]).score_samples(X[500:])
    assert np.allclose(ours, sk, atol=1e-8)


def test_lof_hand_example_and_validation():
    P = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [3, 0]], dtype=float)
    lof = LocalOutlierFactor(2).fit(P).lof_
    assert np.allclose(lof[:4], 1.0, atol=1e-6)
    assert np.isclose(lof[4], (2 + np.sqrt(5)) / 2, atol=1e-6)
    with pytest.raises(ValueError):
        LocalOutlierFactor(5).fit(P)


def test_lof_is_about_one_for_uniform_density():
    X = np.random.default_rng(5).uniform(size=(500, 2))
    assert 0.9 < np.median(LocalOutlierFactor(20).fit(X).lof_) < 1.1


def test_roc_auc_and_average_precision_match_sklearn_with_ties():
    rng = np.random.default_rng(6)
    y = (rng.random(300) < 0.1).astype(int)
    s = np.round(rng.normal(size=300) + 1.5 * y, 1)          # many ties
    assert np.isclose(roc_auc(y, s), roc_auc_score(y, s))
    assert np.isclose(average_precision(y, s), average_precision_score(y, s))
    p, r = precision_recall_points(y, s)
    p_sk, r_sk, _ = precision_recall_curve(y, s)
    assert np.allclose(sorted(zip(r, p)), sorted((a, b) for a, b in zip(r_sk, p_sk) if a > 0))


def test_precision_at_k_and_random_baseline():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0])
    s = np.array([0.9, 0.8, 0.7, 0.1, 0.2, 0.3, 0.05, 0.0])
    assert precision_at_k(y, s, 2) == 0.5 and precision_at_k(y, s, 3) == pytest.approx(2 / 3)
    rng = np.random.default_rng(7)
    yy = (rng.random(20000) < 0.05).astype(int)
    assert abs(average_precision(yy, rng.random(20000)) - yy.mean()) < 0.01


def test_lof_beats_global_methods_on_local_anomalies(two_density):
    X, y = two_density
    lof = LocalOutlierFactor(20).fit(X).lof_
    forest = IsolationForest(100, 256, 0).fit(X).score_samples(X)
    assert average_precision(y, lof) > average_precision(y, forest) > average_precision(y, mahalanobis_scores(X))


def test_mahalanobis_matches_sklearn_empirical_covariance():
    from sklearn.covariance import EmpiricalCovariance
    X = StandardScaler().fit_transform(load_breast_cancer(return_X_y=True)[0][:300])
    n = len(X)
    ec = EmpiricalCovariance().fit(X).mahalanobis(X)      # uses the divisor-n covariance
    assert np.allclose(mahalanobis_scores(X) * n / (n - 1), ec, rtol=1e-6)


# ----------------------------------------------------------------- exercises

def test_exercise1_zscore_bound_is_attained_and_never_exceeded():
    for n in [3, 10, 25]:
        assert np.isclose(zscore(extreme_sample(n, 7.0)).max(), max_zscore_bound(n))
    rng = np.random.default_rng(8)
    for _ in range(200):
        x = rng.standard_cauchy(12)
        assert zscore(x).max() <= max_zscore_bound(12) + 1e-9
    assert max_zscore_bound(10) == 3.0


def test_exercise2_isolation_score_landmarks():
    c = float(average_path_length(256))
    assert isolation_score(c, 256) == pytest.approx(0.5)
    assert isolation_score(c / 2, 256) == pytest.approx(2 ** -0.5)
    assert isolation_score(0.0, 256) == 1.0
    assert isolation_score(255, 256) < 1e-6


def test_exercise3_whitening_equals_mahalanobis():
    X = np.random.default_rng(9).normal(size=(200, 4)) @ np.random.default_rng(10).normal(size=(4, 4))
    assert np.allclose(whitened_squared_norm(X), mahalanobis_scores(X))


def test_exercise4_false_alarm_threshold_achieves_rate():
    rng = np.random.default_rng(11)
    train_scores = rng.normal(size=20000)
    fresh = rng.normal(size=20000)
    for rate in [0.01, 0.05]:
        thr = false_alarm_threshold(train_scores, rate)
        assert abs(np.mean(fresh > thr) - rate) < 0.006


def test_exercise5_group_anomalies_need_k_above_group_size():
    rows = {k: (m, auc, ap) for k, m, auc, ap in group_anomaly_lof([5, 14, 15, 30])}
    assert rows[5][0] < 1.2 and rows[14][0] < 1.2           # group looks like a normal cluster
    assert rows[5][1] < 0.6 and rows[14][1] < 0.4
    assert rows[30][1] > 0.99 and rows[30][2] > 0.95 and rows[30][0] > 3
