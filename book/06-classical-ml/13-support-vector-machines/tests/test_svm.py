import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, make_blobs, make_moons
from sklearn.metrics.pairwise import polynomial_kernel as sk_poly, rbf_kernel as sk_rbf
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from svm_scratch import (KernelSVMScratch, LinearSVMScratch, hinge_loss, polynomial_kernel,
                         primal_objective, rbf_kernel)
from svm_solutions import is_psd, pegasos, poly2_feature_map, sigmoid_kernel, weights_from_dual


@pytest.fixture(scope="module")
def cancer():
    X, y = load_breast_cancer(return_X_y=True)
    X = StandardScaler().fit_transform(X[:300])
    return X, np.where(y[:300] == 1, 1, -1)


def test_hinge_loss_values():
    np.testing.assert_allclose(hinge_loss(np.array([-1.0, 0.0, 0.5, 1.0, 3.0])), [2, 1, 0.5, 0, 0])


def test_kernels_match_sklearn():
    rng = np.random.default_rng(0)
    A, B = rng.normal(size=(7, 4)), rng.normal(size=(5, 4))
    np.testing.assert_allclose(rbf_kernel(A, B, gamma=0.3), sk_rbf(A, B, gamma=0.3), atol=1e-12)
    np.testing.assert_allclose(polynomial_kernel(A, B, degree=3, gamma=0.5, coef0=1.0),
                               sk_poly(A, B, degree=3, gamma=0.5, coef0=1.0), atol=1e-10)


def test_linear_svm_near_exact_optimum(cancer):
    X, y = cancer
    C = 0.1
    ours = LinearSVMScratch(C=C, n_iter=4000).fit(X, y)
    ref = SVC(kernel="linear", C=C, tol=1e-7).fit(X, y)
    opt = primal_objective(ref.coef_[0], ref.intercept_[0], X, y, C)
    got = primal_objective(ours.coef_, ours.intercept_, X, y, C)
    assert opt <= got <= opt * 1.005
    assert np.mean(ours.predict(X) == ref.predict(X)) > 0.98


def test_hard_margin_toy():
    X = np.array([[1.0, 1.0], [2.0, 3.0], [-1.0, -1.0], [-2.0, -1.0]])
    y = np.array([1, 1, -1, -1])
    m = KernelSVMScratch(C=1e6, kernel="linear", tol=1e-10).fit(X, y)
    w = weights_from_dual(m.dual_coef_, m.support_vectors_)
    np.testing.assert_allclose(w, [0.5, 0.5], atol=1e-8)
    assert m.intercept_ == pytest.approx(0.0, abs=1e-8)
    assert sorted(m.support_.tolist()) == [0, 2]


@pytest.mark.parametrize("kernel,params", [("rbf", {"gamma": 1.0}), ("poly", {"degree": 3, "gamma": 0.5, "coef0": 1.0}),
                                           ("linear", {})])
def test_smo_matches_libsvm(kernel, params):
    X, y = make_moons(n_samples=120, noise=0.25, random_state=3)
    y = np.where(y == 1, 1, -1)
    ours = KernelSVMScratch(C=2.0, kernel=kernel, tol=1e-7, **params).fit(X, y)
    sk = SVC(C=2.0, kernel=kernel, tol=1e-7, **params).fit(X, y)
    np.testing.assert_allclose(ours.decision_function(X), sk.decision_function(X), atol=1e-4)
    assert abs(ours.alpha_ @ y) < 1e-9
    assert np.all(ours.alpha_ >= -1e-12) and np.all(ours.alpha_ <= 2.0 + 1e-12)


def test_kkt_conditions_hold():
    X, y = make_blobs(n_samples=80, centers=2, cluster_std=2.0, random_state=0)
    y = np.where(y == 1, 1, -1)
    C = 1.0
    m = KernelSVMScratch(C=C, kernel="rbf", gamma=0.2, tol=1e-8).fit(X, y)
    yf = y * m.decision_function(X)
    a = m.alpha_
    assert np.all(yf[a < 1e-8] >= 1 - 1e-5)
    free = (a > 1e-6) & (a < C - 1e-6)
    np.testing.assert_allclose(yf[free], 1.0, atol=1e-5)
    assert np.all(yf[a > C - 1e-8] <= 1 + 1e-5)


def test_bad_labels_rejected():
    with pytest.raises(ValueError):
        LinearSVMScratch().fit(np.zeros((3, 2)), np.array([0, 1, 1]))
    with pytest.raises(ValueError):
        KernelSVMScratch(kernel="nope").fit(np.zeros((2, 2)), np.array([-1, 1]))


def test_poly2_feature_map_matches_kernel():
    rng = np.random.default_rng(1)
    for d in [1, 2, 5]:
        x, z = rng.normal(size=d), rng.normal(size=d)
        phx = poly2_feature_map(x)
        assert len(phx) == 1 + d + d * (d + 1) // 2
        assert phx @ poly2_feature_map(z) == pytest.approx((x @ z + 1) ** 2)


def test_weights_from_dual_matches_coef(cancer):
    X, y = cancer
    sk = SVC(kernel="linear", C=0.5).fit(X, y)
    np.testing.assert_allclose(weights_from_dual(sk.dual_coef_[0], sk.support_vectors_), sk.coef_[0], atol=1e-10)


def test_pegasos_close_to_optimum(cancer):
    X, y = cancer
    n = len(y)
    C = 0.1
    lam = 1.0 / (n * C)
    w, b = pegasos(X, y, lam, n_epochs=60, seed=0)
    ref = SVC(kernel="linear", C=C).fit(X, y)
    opt = primal_objective(ref.coef_[0], ref.intercept_[0], X, y, C)
    assert primal_objective(w, b, X, y, C) <= opt * 1.05


def test_sigmoid_kernel_can_be_indefinite_and_rbf_is_psd():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(30, 3))
    assert is_psd(rbf_kernel(A, A, gamma=0.7))
    assert is_psd(polynomial_kernel(A, A, degree=2))
    assert not is_psd(sigmoid_kernel(A, A, gamma=1.0, coef0=-1.0))
