import numpy as np
import pytest
from scipy.stats import multivariate_normal
from sklearn.decomposition import FactorAnalysis, PCA

from ppca import (factor_analysis_em, ppca_covariance, ppca_em, ppca_loglik, ppca_ml, ppca_posterior, sample_ppca,
                  subspace_distance)
from ppca_solutions import (marginal_covariance_1d, ml_noise_and_loading_norms, n_parameters, ppca_em_missing,
                            rotation_invariance_gap)

B0 = np.array([[2.0, 0.0], [1.0, 1.5], [0.0, 1.0], [1.0, -1.0], [0.5, 0.5]])
MU0 = np.array([1.0, 0.0, -1.0, 2.0, 0.0])
X, Z = sample_ppca(4000, B0, MU0, 0.25, seed=1)


def test_marginal_covariance_is_low_rank_plus_noise():
    big, _ = sample_ppca(200000, B0, MU0, 0.25, seed=7)
    assert np.abs(np.cov(big, rowvar=False) - ppca_covariance(B0, 0.25)).max() < 0.08


def test_posterior_matches_joint_conditioning():
    C = ppca_covariance(B0, 0.25)
    m, S = ppca_posterior(X[0], MU0, B0, 0.25)
    assert np.allclose(m, B0.T @ np.linalg.solve(C, X[0] - MU0))
    assert np.allclose(S, np.eye(2) - B0.T @ np.linalg.solve(C, B0))


def test_posterior_is_vectorized():
    m, _ = ppca_posterior(X[:3], MU0, B0, 0.25)
    assert m.shape == (3, 2)
    assert np.allclose(m[1], ppca_posterior(X[1], MU0, B0, 0.25)[0])


def test_ml_solution_properties():
    mu, B, s2 = ppca_ml(X, 2)
    lam = np.sort(np.linalg.eigvalsh(np.cov(X, rowvar=False, bias=True)))[::-1]
    assert s2 == pytest.approx(lam[2:].mean())
    assert subspace_distance(B0, B) < 0.05
    ll = ppca_loglik(X, mu, B, s2)
    rng = np.random.default_rng(0)
    for _ in range(10):
        assert ppca_loglik(X, mu, B + 0.2 * rng.normal(size=B.shape), s2) < ll
        assert ppca_loglik(X, mu, B, s2 * np.exp(rng.normal(0, 0.3))) < ll + 1e-12


def test_matches_sklearn_pca_score_samples():
    pca = PCA(n_components=2).fit(X)
    mu, B, s2 = ppca_ml(X, 2, ddof=1)
    ours = multivariate_normal(mu, ppca_covariance(B, s2)).logpdf(X)
    assert np.allclose(pca.score_samples(X), ours, atol=1e-8)
    assert s2 == pytest.approx(pca.noise_variance_)


def test_em_converges_to_closed_form():
    mu, B, s2, hist = ppca_em(X, 2, iters=300)
    mu0, B0h, s20 = ppca_ml(X, 2)
    assert np.all(np.diff(hist) > -1e-10)
    assert s2 == pytest.approx(s20, rel=1e-6)
    assert np.allclose(ppca_covariance(B, s2), ppca_covariance(B0h, s20), atol=1e-6)


def test_small_noise_limit_is_pca_projection():
    gaps = []
    for sg in (0.3, 0.03):
        Xs, _ = sample_ppca(300, B0, MU0, sg**2, seed=2)
        m, B, s2 = ppca_ml(Xs, 2)
        codes, _ = ppca_posterior(Xs, m, B, s2)
        pc = PCA(2).fit(Xs)
        gaps.append(np.abs(m + codes @ B.T - pc.inverse_transform(pc.transform(Xs))).max())
    assert gaps[1] < gaps[0] / 50


def test_factor_analysis_matches_sklearn():
    noise = np.array([0.1, 0.8, 0.2, 0.5, 0.3])
    Xf = X + np.random.default_rng(3).normal(size=X.shape) * noise
    _, _, psi, hist = factor_analysis_em(Xf, 2, iters=3000)
    fa = FactorAnalysis(n_components=2, tol=1e-9, max_iter=10000, svd_method="lapack").fit(Xf)
    assert np.all(np.diff(hist) > -1e-9)
    assert np.allclose(psi, fa.noise_variance_, atol=2e-3)
    mu, B, s2 = ppca_ml(Xf, 2)
    assert hist[-1] > ppca_loglik(Xf, mu, B, s2)


def test_exercises():
    assert np.allclose(np.linalg.eigvalsh(marginal_covariance_1d([1, 2], 0.5)), [0.5, 5.5])
    s2, norms = ml_noise_and_loading_norms([5, 2, 0.4, 0.2], 2)
    assert s2 == pytest.approx(0.3) and np.allclose(norms, np.sqrt([4.7, 1.7]))
    assert rotation_invariance_gap(X, 2) < 1e-9
    assert n_parameters(5, 2, "ppca") == 10 and n_parameters(100, 5, "ppca") == 491
    assert n_parameters(6, 3, "fa") == n_parameters(6, 3, "full") == 21
    assert n_parameters(7, 3, "fa") < n_parameters(7, 3, "full")


def test_exercise_missing_data():
    Xs, _ = sample_ppca(300, B0, MU0, 0.04, seed=4)
    Xm = Xs.copy()
    Xm[np.random.default_rng(5).random(Xm.shape) < 0.1] = np.nan
    _, B, s2 = ppca_em_missing(Xm, 2, iters=60)
    assert subspace_distance(B0, B) < 0.15
