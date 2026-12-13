import numpy as np
import pytest
from sklearn.kernel_approximation import RBFSampler
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.metrics.pairwise import polynomial_kernel as sk_poly
from sklearn.metrics.pairwise import rbf_kernel as sk_rbf

from kernels_rkhs import (KernelRidgeScratch, is_psd, linear_kernel, min_eigenvalue,
                          poly2_features, polynomial_kernel, rbf_kernel, sq_distances)
from kernel_solutions import (krr_loo_residuals, min_kernel, quad_features_2d,
                              random_fourier_features)

rng = np.random.default_rng(0)
X = rng.normal(size=(40, 3))


def test_kernels_match_sklearn():
    np.testing.assert_allclose(rbf_kernel(X, X, 0.3), sk_rbf(X, X, gamma=0.3), atol=1e-12)
    np.testing.assert_allclose(polynomial_kernel(X, X, 4, 0.5, 2.0),
                               sk_poly(X, X, degree=4, gamma=0.5, coef0=2.0), rtol=1e-12)
    assert np.all(sq_distances(X, X) >= 0)


def test_feature_maps_reproduce_kernels():
    np.testing.assert_allclose(poly2_features(X, 1.5) @ poly2_features(X, 1.5).T,
                               polynomial_kernel(X, X, 2, 1.0, 1.5), rtol=1e-10)
    X2 = rng.normal(size=(10, 2))
    np.testing.assert_allclose(quad_features_2d(X2) @ quad_features_2d(X2).T,
                               linear_kernel(X2, X2) ** 2, rtol=1e-10)


def test_psd_checks_and_closure():
    lin, rbf = linear_kernel(X, X), rbf_kernel(X, X, 0.5)
    for K in (lin, rbf, rbf + lin, rbf * lin, np.exp(lin / 5), 3 * rbf):
        assert is_psd(K)
    assert not is_psd(sq_distances(X, X))
    assert not is_psd(np.sqrt(sq_distances(X, X)))
    assert not is_psd(np.array([[1.0, 2.0], [0.0, 1.0]]))      # not symmetric
    assert min_eigenvalue(np.array([[0.0, 1.0], [1.0, 0.0]])) == pytest.approx(-1.0)
    x = rng.uniform(0, 5, 30)
    assert is_psd(min_kernel(x, x))
    assert not is_psd(linear_kernel(X, X) - 1)


def test_krr_matches_sklearn():
    x = np.sort(rng.uniform(-3, 3, 50))[:, None]
    y = np.sin(x[:, 0]) + 0.1 * rng.normal(size=50)
    xt = np.linspace(-3, 3, 11)[:, None]
    for lam, gamma in ((0.1, 0.5), (1.0, 2.0)):
        mine = KernelRidgeScratch(lambda A, B: rbf_kernel(A, B, gamma), lam).fit(x, y)
        sk = KernelRidge(alpha=lam, kernel="rbf", gamma=gamma).fit(x, y)
        np.testing.assert_allclose(mine.alpha_, sk.dual_coef_, atol=1e-9)
        np.testing.assert_allclose(mine.predict(xt), sk.predict(xt), atol=1e-10)
    with pytest.raises(ValueError):
        KernelRidgeScratch(linear_kernel, 0.0)


def test_linear_krr_is_ridge_and_norm_formula():
    y = X @ np.array([1.0, -2.0, 0.5]) + 0.1 * rng.normal(size=40)
    krr = KernelRidgeScratch(linear_kernel, 2.0).fit(X, y)
    ridge = Ridge(alpha=2.0, fit_intercept=False).fit(X, y)
    np.testing.assert_allclose(krr.predict(X), ridge.predict(X), atol=1e-10)
    # for the linear kernel, ||f||_H = ||w|| with w = X^T alpha
    assert krr.rkhs_norm() == pytest.approx(np.linalg.norm(X.T @ krr.alpha_))


def test_reproducing_property_and_cauchy_schwarz():
    centers, alpha = rng.normal(size=(6, 2)), rng.normal(size=6)
    k = lambda A, B: rbf_kernel(A, B, 0.7)
    norm = np.sqrt(alpha @ k(centers, centers) @ alpha)
    pts = rng.normal(size=(500, 2)) * 2
    f = k(pts, centers) @ alpha
    assert np.all(np.abs(f) <= norm + 1e-12)


def test_loo_formula_matches_refitting():
    x = rng.uniform(-2, 2, (20, 1))
    y = np.cos(2 * x[:, 0]) + 0.1 * rng.normal(size=20)
    K, lam = rbf_kernel(x, x, 1.0), 0.3
    brute = []
    for i in range(20):
        keep = np.arange(20) != i
        m = KernelRidgeScratch(lambda A, B: rbf_kernel(A, B, 1.0), lam).fit(x[keep], y[keep])
        brute.append(y[i] - m.predict(x[i:i + 1])[0])
    np.testing.assert_allclose(krr_loo_residuals(K, y, lam), brute, atol=1e-10)


def test_random_fourier_features_converge_and_match_sklearn():
    Xs = rng.normal(size=(30, 2))
    K = rbf_kernel(Xs, Xs, 0.5)
    errs = [np.abs(random_fourier_features(Xs, D, 0.5, 1) @ random_fourier_features(Xs, D, 0.5, 1).T - K).max()
            for D in (100, 10_000)]
    assert errs[1] < errs[0] / 4 and errs[1] < 0.05
    Zs = RBFSampler(gamma=0.5, n_components=20_000, random_state=0).fit_transform(Xs)
    assert np.abs(Zs @ Zs.T - K).max() < 0.05


def test_ridge_on_random_features_approaches_krr():
    x = np.sort(rng.uniform(-3, 3, 60))[:, None]
    y = np.sin(x[:, 0]) + 0.1 * rng.normal(size=60)
    xt = np.linspace(-3, 3, 13)[:, None]
    exact = KernelRidgeScratch(lambda A, B: rbf_kernel(A, B, 0.5), 0.5).fit(x, y).predict(xt)
    gaps = []
    for D in (20, 5000):
        Z = random_fourier_features(np.vstack([x, xt]), D, 0.5, seed=3)
        r = Ridge(alpha=0.5, fit_intercept=False).fit(Z[:60], y)
        gaps.append(np.abs(r.predict(Z[60:]) - exact).max())
    assert gaps[1] < gaps[0] and gaps[1] < 0.05
