import warnings

import numpy as np
import pytest
from scipy.stats import multivariate_normal
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture

from gmm_em import (bic, e_step, fit_gmm, init_params, log_gaussian, log_likelihood, m_step,
                    n_free_parameters)
from gmm_solutions import (fit_bernoulli_mixture, responsibility_1d, sample_gmm,
                           shared_sigma_responsibilities)

rng = np.random.default_rng(0)
X1 = np.concatenate([rng.normal(-2, 0.5, 150), rng.normal(1, 1.0, 250), rng.normal(5, 0.7, 100)])[:, None]
X2 = np.vstack([rng.multivariate_normal([0, 0], [[1, 0.6], [0.6, 1]], 200),
                rng.multivariate_normal([4, 1], [[0.6, -0.3], [-0.3, 0.5]], 150),
                rng.multivariate_normal([1, 5], [[1.5, 0], [0, 0.3]], 150)])


def test_log_gaussian_matches_scipy():
    cov = np.array([[2.0, 0.3, 0.1], [0.3, 1.0, -0.2], [0.1, -0.2, 0.5]])
    X = rng.normal(size=(20, 3))
    np.testing.assert_allclose(log_gaussian(X, np.ones(3), cov),
                               multivariate_normal(np.ones(3), cov).logpdf(X), rtol=1e-12)


def test_responsibilities_are_posteriors():
    w, m, c = init_params(X2, 3, seed=0)
    resp, ll = e_step(X2, w, m, c)
    np.testing.assert_allclose(resp.sum(1), 1.0)
    dens = np.column_stack([w[k] * multivariate_normal(m[k], c[k]).pdf(X2) for k in range(3)])
    np.testing.assert_allclose(resp, dens / dens.sum(1, keepdims=True), rtol=1e-9)
    assert ll == pytest.approx(np.log(dens.sum(1)).sum())


@pytest.mark.parametrize("X,K", [(X1, 3), (X2, 3), (X2, 5)])
def test_log_likelihood_never_decreases(X, K):
    for seed in range(4):
        r = fit_gmm(X, K, seed=seed, tol=1e-12, max_iter=300, reg_covar=0.0)
        assert np.all(np.diff(r.history) >= -1e-8 * abs(r.history[0]))


def test_m_step_increases_expected_complete_loglik():
    w, m, c = init_params(X2, 3, seed=1)
    resp, _ = e_step(X2, w, m, c)

    def q(w, m, c):
        return float(np.sum(resp * np.column_stack([np.log(w[k]) + log_gaussian(X2, m[k], c[k]) for k in range(3)])))

    w2, m2, c2 = m_step(X2, resp)
    best = q(w2, m2, c2)
    for eps in (1e-3, -1e-3):                                    # perturbations cannot do better
        assert q(w2, m2 + eps, c2) <= best
        assert q(w2, m2, c2 * (1 + eps)) <= best


@pytest.mark.parametrize("X,K,seed", [(X1, 3, 1), (X2, 3, 0), (X2, 4, 2)])
def test_matches_sklearn_gaussian_mixture(X, K, seed):
    init = init_params(X, K, seed)
    mine = fit_gmm(X, K, init=init, tol=1e-10, reg_covar=1e-6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        sk = GaussianMixture(K, covariance_type="full", tol=1e-10, reg_covar=1e-6, max_iter=500,
                             weights_init=init[0], means_init=init[1],
                             precisions_init=np.linalg.inv(init[2])).fit(X)
    assert mine.n_iter == sk.n_iter_
    np.testing.assert_allclose(mine.weights, sk.weights_, atol=1e-8)
    np.testing.assert_allclose(mine.means, sk.means_, atol=1e-8)
    np.testing.assert_allclose(mine.covs, sk.covariances_, atol=1e-8)
    assert mine.history[-1] == pytest.approx(sk.score(X) * len(X), rel=1e-10)
    assert bic(X, mine) == pytest.approx(sk.bic(X), rel=1e-10)
    np.testing.assert_array_equal(mine.predict(X), sk.predict(X))


def test_parameter_count_and_bic_choice():
    assert n_free_parameters(3, 2) == 2 + 6 + 9
    bics = []
    for K in (1, 2, 3, 4):
        r = max((fit_gmm(X2, K, seed=s, tol=1e-8, reg_covar=1e-6) for s in range(4)),
                key=lambda r: r.history[-1])
        bics.append(bic(X2, r))
    assert int(np.argmin(bics)) + 1 == 3


def test_exercise_responsibilities():
    r = responsibility_1d(0.5, [0.5, 0.5], [0.0, 2.0], [1.0, 1.0])
    assert r[0] == pytest.approx(1 / (1 + np.exp(-1)))
    assert responsibility_1d(1.0, [0.5, 0.5], [0.0, 2.0], [1.0, 1.0])[0] == pytest.approx(0.5)
    means = np.array([[0.0, 0.0], [3.0, 0.0], [0.0, 3.0]])
    pts = rng.normal(size=(50, 2)) * 2
    hard = shared_sigma_responsibilities(pts, means, 0.01)
    nearest = ((pts[:, None] - means[None]) ** 2).sum(-1).argmin(1)
    np.testing.assert_allclose(hard, np.eye(3)[nearest], atol=1e-9)


def test_exercise_sample_and_recover():
    w = np.array([0.5, 0.3, 0.2])
    mu = np.array([[0.0, 0.0], [5.0, 0.0], [0.0, 5.0]])
    cov = np.array([np.eye(2), [[1.0, 0.5], [0.5, 1.0]], 0.5 * np.eye(2)])
    X, z = sample_gmm(w, mu, cov, 3000, seed=1)
    assert abs(np.mean(z == 0) - 0.5) < 0.03
    r = max((fit_gmm(X, 3, seed=s, tol=1e-8, reg_covar=1e-6) for s in range(4)), key=lambda r: r.history[-1])
    match = [int(np.argmin(((r.means - m) ** 2).sum(1))) for m in mu]   # fitted component nearest each true mean
    assert sorted(match) == [0, 1, 2]
    np.testing.assert_allclose(r.means[match], mu, atol=0.1)
    np.testing.assert_allclose(r.weights[match], w, atol=0.03)


def test_exercise_bernoulli_mixture_monotone():
    rng2 = np.random.default_rng(3)
    protos = np.array([[0.9] * 5 + [0.1] * 5, [0.1] * 5 + [0.9] * 5])
    z = rng2.integers(0, 2, 400)
    X = (rng2.random((400, 10)) < protos[z]).astype(float)
    w, theta, hist = fit_bernoulli_mixture(X, 2, n_iter=60, seed=0)
    assert np.all(np.diff(hist) >= -1e-9)
    assert np.allclose(np.sort(theta[:, 0]), [0.1, 0.9], atol=0.06)
    assert w.sum() == pytest.approx(1.0)


def test_gradients_match_finite_differences_and_vanish_at_fixed_point():
    from gmm_em import grad_covs, grad_means, grad_weight_logits, init_params, log_likelihood
    rng = np.random.default_rng(7)
    X = np.vstack([rng.multivariate_normal([0, 0], [[1, 0.4], [0.4, 0.8]], 150),
                   rng.multivariate_normal([4, 3], [[0.7, -0.2], [-0.2, 1.2]], 120)])
    w, m, c = init_params(X, 2, 0)
    eps = 1e-6
    # means
    gm = grad_means(X, w, m, c)
    for k in range(2):
        for j in range(2):
            mp, mm = m.copy(), m.copy()
            mp[k, j] += eps; mm[k, j] -= eps
            num = (log_likelihood(X, w, mp, c) - log_likelihood(X, w, mm, c)) / (2 * eps)
            assert num == pytest.approx(gm[k, j], rel=1e-5, abs=1e-5)
    # covariances along a symmetric direction
    G = grad_covs(X, w, m, c)
    S = np.array([[1.0, 0.3], [0.3, -0.5]])
    for k in range(2):
        cp, cm = c.copy(), c.copy()
        cp[k] += eps * S; cm[k] -= eps * S
        num = (log_likelihood(X, w, m, cp) - log_likelihood(X, w, m, cm)) / (2 * eps)
        assert num == pytest.approx(np.sum(G[k] * S), rel=1e-5, abs=1e-5)
    # weight logits
    a = np.log(w)
    sm = lambda v: np.exp(v) / np.exp(v).sum()
    ga = grad_weight_logits(X, w, m, c)
    for k in range(2):
        e = np.zeros(2); e[k] = eps
        num = (log_likelihood(X, sm(a + e), m, c) - log_likelihood(X, sm(a - e), m, c)) / (2 * eps)
        assert num == pytest.approx(ga[k], rel=1e-5, abs=1e-5)
    # at the EM fixed point all three gradients vanish
    fit = fit_gmm(X, 2, seed=0, tol=1e-14, max_iter=20000)
    assert np.abs(grad_means(X, fit.weights, fit.means, fit.covs)).max() < 1e-4
    assert np.abs(grad_covs(X, fit.weights, fit.means, fit.covs)).max() < 1e-4
    assert np.abs(grad_weight_logits(X, fit.weights, fit.means, fit.covs)).max() < 1e-4


# ---------- covariance types and anomaly detection ----------

def test_parameter_count_formula_matches_sklearn():
    from sklearn.mixture import GaussianMixture
    from gmm_em import make_gmm_anomaly_data, n_parameters
    X, _ = make_gmm_anomaly_data(300, 0)
    for K in (1, 3, 5):
        for ctype in ("full", "tied", "diag", "spherical"):
            g = GaussianMixture(K, covariance_type=ctype, random_state=0).fit(X)
            assert n_parameters(K, 2, ctype) == g._n_parameters()
    assert n_parameters(4, 20, "full") == 3 + 80 + 840
    assert n_parameters(4, 20, "spherical") == 3 + 80 + 4


def test_full_covariance_has_best_bic_on_tilted_clusters():
    from sklearn.mixture import GaussianMixture
    from gmm_em import make_gmm_anomaly_data
    X, _ = make_gmm_anomaly_data(600, 0)
    bics = {c: GaussianMixture(4, covariance_type=c, n_init=2, random_state=0).fit(X).bic(X)
            for c in ("full", "tied", "diag", "spherical")}
    assert min(bics, key=bics.get) == "full"


def test_flagged_training_fraction_equals_percentile():
    from sklearn.mixture import GaussianMixture
    from gmm_em import make_gmm_anomaly_data
    X, _ = make_gmm_anomaly_data(1000, 0)
    s = GaussianMixture(4, random_state=0).fit(X).score_samples(X)
    for q in (1, 2, 10):
        assert abs(np.mean(s < np.percentile(s, q)) - q / 100) < 0.002


def test_anomalies_get_lower_density_and_contamination_hurts_recall():
    from sklearn.mixture import GaussianMixture
    from gmm_em import make_gmm_anomaly_data
    X_clean, _ = make_gmm_anomaly_data(800, 0, seed=0)
    X_dirty, _ = make_gmm_anomaly_data(800, 160, seed=0)
    X_test, odd = make_gmm_anomaly_data(1000, 100, seed=1)

    def recall(Xtr):
        g = GaussianMixture(4, n_init=3, random_state=0).fit(Xtr)
        flagged = g.score_samples(X_test) < np.percentile(g.score_samples(Xtr), 2)
        return (flagged & odd).sum() / odd.sum()

    g = GaussianMixture(4, n_init=3, random_state=0).fit(X_clean)
    s = g.score_samples(X_test)
    assert np.median(s[odd]) < np.median(s[~odd]) - 3
    assert recall(X_clean) > recall(X_dirty) + 0.3
