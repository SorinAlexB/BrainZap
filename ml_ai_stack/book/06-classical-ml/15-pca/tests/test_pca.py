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


def _wine():
    X = load_wine().data
    return (X - X.mean(axis=0)) / X.std(axis=0)


def test_reconstruction_loss_is_discarded_eigenvalues():
    from pca_scratch import reconstruction_loss
    X = _wine()
    for k in (1, 3, 7):
        B = PCAScratch(k).fit(X).components_.T
        lam = np.sort(np.linalg.eigvalsh(np.cov(X, rowvar=False)))[::-1]
        assert reconstruction_loss(X, B) == pytest.approx(lam[k:].sum())


def test_random_bases_never_beat_pca():
    from pca_scratch import random_orthonormal_basis, reconstruction_loss
    X = _wine()
    best = reconstruction_loss(X, PCAScratch(3).fit(X).components_.T)
    rng = np.random.default_rng(0)
    assert all(reconstruction_loss(X, random_orthonormal_basis(13, 3, rng)) >= best - 1e-12 for _ in range(300))


def test_best_codes_are_projection_and_residual_orthogonal():
    from pca_scratch import best_codes, random_orthonormal_basis
    X = _wine()
    Xc = X - X.mean(axis=0)
    B = random_orthonormal_basis(13, 4, np.random.default_rng(1))
    Z = best_codes(X, B)
    assert np.allclose(Z, Xc @ B)
    assert np.allclose((Xc - Z @ B.T) @ B, 0, atol=1e-10)


def test_max_variance_equals_min_reconstruction():
    from pca_scratch import reconstruction_loss
    X = _wine()
    Sigma = np.cov(X, rowvar=False)
    B = PCAScratch(3).fit(X).components_.T
    assert np.trace(Sigma) - np.trace(B.T @ Sigma @ B) == pytest.approx(reconstruction_loss(X, B))


def test_pca_gram_matches_svd_on_wide_data():
    from pca_scratch import pca_gram
    rs = np.random.default_rng(2)
    X = rs.normal(size=(30, 800)) @ np.diag(np.linspace(3, 0.2, 800))
    vals, comps = pca_gram(X, 4)
    ref = PCAScratch(4).fit(X)
    assert np.allclose(vals, ref.explained_variance_)
    assert np.allclose(comps, ref.components_, atol=1e-8)
    assert np.allclose(comps @ comps.T, np.eye(4), atol=1e-10)
    full_vals = np.linalg.eigvalsh(np.cov(X, rowvar=False))
    assert np.sum(full_vals > 1e-8) == 29


# ---------- randomized PCA, incremental PCA, random projection ----------

def test_randomized_pca_exact_on_low_rank_matrix():
    from scipy.linalg import subspace_angles
    from randomized_pca import make_low_rank_plus_noise, randomized_pca
    A = make_low_rank_plus_noise(600, 200, rank=10, noise=0.0)
    Ac = A - A.mean(axis=0)
    _, s, Vt = np.linalg.svd(Ac, full_matrices=False)
    comps, s_r = randomized_pca(A, 10, n_power=2)
    assert subspace_angles(Vt[:10].T, comps.T).max() < 1e-6
    assert np.allclose(s_r, s[:10], atol=1e-8)


def test_power_iterations_improve_the_subspace():
    from scipy.linalg import subspace_angles
    from randomized_pca import make_low_rank_plus_noise, randomized_pca
    A = make_low_rank_plus_noise(800, 300, rank=10, noise=0.2)
    _, _, Vt = np.linalg.svd(A - A.mean(axis=0), full_matrices=False)
    angles = [subspace_angles(Vt[:10].T, randomized_pca(A, 10, n_power=q)[0].T).max() for q in (0, 1, 3)]
    assert angles[0] > angles[1] > angles[2]


def test_incremental_pca_over_memmap_matches_batch_subspace(tmp_path):
    from scipy.linalg import subspace_angles
    from sklearn.decomposition import PCA, IncrementalPCA
    from randomized_pca import make_low_rank_plus_noise
    A = make_low_rank_plus_noise(1500, 120, rank=8, noise=0.1)
    path = tmp_path / "m.dat"
    mm = np.memmap(path, dtype="float64", mode="w+", shape=A.shape)
    mm[:] = A
    mm.flush()
    mm = np.memmap(path, dtype="float64", mode="r", shape=A.shape)
    inc = IncrementalPCA(n_components=8)
    for i in range(0, len(mm), 250):
        inc.partial_fit(np.asarray(mm[i:i + 250]))
    batch = PCA(8, svd_solver="full").fit(A)
    assert subspace_angles(inc.components_.T, batch.components_.T).max() < 1e-2


def test_jl_bound_matches_sklearn_and_pairs_are_preserved():
    from sklearn.random_projection import johnson_lindenstrauss_min_dim
    from random_projection_scratch import (distance_ratios, fraction_within, gaussian_projection, jl_bound,
                                           jl_min_dim, sparse_projection)
    for m, eps in ((300, 0.25), (1000, 0.1), (10 ** 6, 0.3)):
        assert int(np.floor(jl_bound(m, eps))) == johnson_lindenstrauss_min_dim(m, eps=eps)
        assert jl_min_dim(m, eps) >= jl_bound(m, eps)
    X = np.random.default_rng(0).normal(size=(120, 2000))
    d = jl_min_dim(120, 0.3)
    for R in (gaussian_projection(2000, d), sparse_projection(2000, d, 1 / 3), sparse_projection(2000, d)):
        assert fraction_within(distance_ratios(X, X @ R), 0.3) >= 0.99


def test_projection_matrices_preserve_expected_squared_length():
    from random_projection_scratch import gaussian_projection, sparse_projection
    x = np.random.default_rng(1).normal(size=3000)
    for R in (gaussian_projection(3000, 400, seed=2), sparse_projection(3000, 400, seed=2)):
        assert abs(np.sum((x @ R) ** 2) / np.sum(x ** 2) - 1) < 0.2
    R = sparse_projection(3000, 400, density=1 / 3, seed=0)
    assert abs((R != 0).mean() - 1 / 3) < 0.01 and set(np.unique(np.abs(R[R != 0]).round(8))) == {round(np.sqrt(3 / 400), 8)}
