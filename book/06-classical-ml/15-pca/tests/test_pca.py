import numpy as np
import pytest
from sklearn.datasets import load_digits, load_wine
from sklearn.decomposition import PCA

from pca_scratch import PCAScratch, align_signs, flip_signs, pca_by_eigh, reconstruction_mse
from pca_solutions import denoise, power_iteration_top_component, score_covariance, whiten


@pytest.fixture(scope="module")
def wine_std():
    X = load_wine().data
    return (X - X.mean(0)) / X.std(0, ddof=1)


def test_matches_sklearn_exactly(wine_std):
    ours = PCAScratch(5).fit(wine_std)
    sk = PCA(n_components=5, svd_solver="full").fit(wine_std)
    np.testing.assert_allclose(ours.components_, sk.components_, atol=1e-10)
    np.testing.assert_allclose(ours.explained_variance_, sk.explained_variance_, rtol=1e-10)
    np.testing.assert_allclose(ours.explained_variance_ratio_, sk.explained_variance_ratio_, rtol=1e-10)
    np.testing.assert_allclose(ours.singular_values_, sk.singular_values_, rtol=1e-10)
    np.testing.assert_allclose(ours.transform(wine_std), sk.transform(wine_std), atol=1e-9)


def test_svd_and_eigh_agree(wine_std):
    vals, vecs = pca_by_eigh(wine_std, 4)
    p = PCAScratch(4).fit(wine_std)
    np.testing.assert_allclose(vals, p.explained_variance_, rtol=1e-9)
    np.testing.assert_allclose(vecs, p.components_, atol=1e-8)


def test_components_orthonormal_and_variance_sorted(wine_std):
    p = PCAScratch().fit(wine_std)
    np.testing.assert_allclose(p.components_ @ p.components_.T, np.eye(13), atol=1e-10)
    assert np.all(np.diff(p.explained_variance_) <= 1e-12)
    assert p.explained_variance_.sum() == pytest.approx(np.var(wine_std, axis=0, ddof=1).sum())
    assert p.explained_variance_ratio_.sum() == pytest.approx(1.0)


def test_full_rank_reconstruction_is_exact_and_error_is_discarded_variance(wine_std):
    full = PCAScratch().fit(wine_std)
    np.testing.assert_allclose(full.inverse_transform(full.transform(wine_std)), wine_std, atol=1e-10)
    n = len(wine_std)
    for k in [1, 3, 7]:
        p = PCAScratch(k).fit(wine_std)
        expected = full.explained_variance_[k:].sum() * (n - 1) / n
        assert reconstruction_mse(wine_std, p) == pytest.approx(expected, rel=1e-9)


def test_variance_fraction_matches_sklearn():
    X = load_digits().data
    for frac in [0.5, 0.8, 0.9, 0.95]:
        assert PCAScratch(frac).fit(X).n_components_ == PCA(n_components=frac).fit(X).n_components_


def test_sign_helpers():
    A = np.array([[0.1, -0.9], [0.6, 0.8]])
    np.testing.assert_allclose(flip_signs(A), [[-0.1, 0.9], [0.6, 0.8]])
    B = np.array([[1.0, 0.0], [0.0, -1.0]])
    np.testing.assert_allclose(align_signs(B, -B), -B)


def test_bad_n_components():
    with pytest.raises(ValueError):
        PCAScratch(20).fit(np.random.default_rng(0).normal(size=(10, 3)))
    with pytest.raises(ValueError):
        PCAScratch().fit(np.ones((1, 3)))


def test_exercise_1_by_hand():
    rng = np.random.default_rng(0)
    L = np.linalg.cholesky(np.array([[3.0, 1.0], [1.0, 3.0]]))
    Z = rng.normal(size=(5000, 2))
    Z = (Z - Z.mean(0)) @ np.linalg.inv(np.linalg.cholesky(np.cov(Z, rowvar=False))).T  # exact identity cov
    X = Z @ L.T
    p = PCAScratch().fit(X)
    np.testing.assert_allclose(p.explained_variance_, [4.0, 2.0], rtol=1e-9)
    np.testing.assert_allclose(np.abs(p.components_[0]), [2 ** -0.5, 2 ** -0.5], atol=1e-9)


def test_scores_uncorrelated(wine_std):
    C = score_covariance(wine_std, 4)
    np.testing.assert_allclose(C, np.diag(PCAScratch(4).fit(wine_std).explained_variance_), atol=1e-9)


def test_power_iteration(wine_std):
    v, lam = power_iteration_top_component(wine_std)
    p = PCAScratch(1).fit(wine_std)
    np.testing.assert_allclose(v, p.components_[0], atol=1e-6)
    assert lam == pytest.approx(p.explained_variance_[0], rel=1e-8)


def test_whiten_matches_sklearn(wine_std):
    W = whiten(wine_std, 3)
    np.testing.assert_allclose(np.cov(W, rowvar=False), np.eye(3), atol=1e-9)
    sk = PCA(n_components=3, whiten=True, svd_solver="full").fit_transform(wine_std)
    np.testing.assert_allclose(W, sk, atol=1e-8)


def test_denoise_gets_closer_to_clean():
    X = load_digits().data
    rng = np.random.default_rng(0)
    noisy = X + rng.normal(scale=4.0, size=X.shape)
    err_noisy = np.mean((noisy - X) ** 2)
    err_denoised = np.mean((denoise(noisy, 20) - X) ** 2)
    assert err_denoised < 0.6 * err_noisy
