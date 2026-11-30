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


def _separable():
    from sklearn.datasets import make_blobs
    X, y01 = make_blobs(40, centers=[[-2, -1], [2, 1.5]], cluster_std=0.8, random_state=0)
    return X, np.where(y01 == 1, 1, -1)


def _overlapping():
    from sklearn.datasets import make_blobs
    X, y01 = make_blobs(60, centers=[[-1, -0.5], [1, 0.8]], cluster_std=1.2, random_state=1)
    return X, np.where(y01 == 1, 1, -1)


def test_normal_vector_and_distance():
    from svm_scratch import distance_to_hyperplane
    w, b = np.array([3.0, 4.0]), -5.0
    xa, xb = np.array([1.0, 0.5]), np.array([-1.0, 2.0])
    assert w @ xa + b == pytest.approx(0) and w @ xb + b == pytest.approx(0)
    assert w @ (xa - xb) == pytest.approx(0)
    x = np.array([4.0, 6.0])
    proj = x - ((w @ x + b) / (w @ w)) * w
    assert distance_to_hyperplane(x[None, :], w, b)[0] == pytest.approx(np.linalg.norm(x - proj))


def test_traditional_and_qp_forms_agree():
    from svm_scratch import hard_margin_qp, max_margin_unit_norm
    X, y = _separable()
    w_u, b_u, r_u = max_margin_unit_norm(X, y)
    w_q, b_q = hard_margin_qp(X, y)
    assert np.linalg.norm(w_u) == pytest.approx(1.0)
    assert r_u == pytest.approx(1 / np.linalg.norm(w_q), abs=1e-5)
    assert np.allclose(w_u, w_q / np.linalg.norm(w_q), atol=1e-4)
    sv = SVC(kernel="linear", C=1e6, tol=1e-8).fit(X, y)
    assert np.allclose(w_q, sv.coef_[0], atol=1e-3)


def test_hinge_upper_bounds_zero_one_loss():
    m = np.linspace(-3, 3, 61)
    assert np.all(hinge_loss(m) >= (m <= 0).astype(float))


def test_convex_hull_view_hard_margin():
    from svm_scratch import closest_hull_points, hard_margin_qp
    X, y = _separable()
    pp, pn, a, b = closest_hull_points(X[y > 0], X[y < 0])
    w, _ = hard_margin_qp(X, y)
    gap = pp - pn
    assert np.allclose(gap / np.linalg.norm(gap), w / np.linalg.norm(w), atol=1e-4)
    assert np.linalg.norm(gap) / 2 == pytest.approx(1 / np.linalg.norm(w), abs=1e-4)
    assert a.sum() == pytest.approx(1) and b.sum() == pytest.approx(1)
    assert a.min() > -1e-9 and b.min() > -1e-9


def test_reduced_hull_recovers_soft_margin():
    from svm_scratch import closest_hull_points
    X, y = _overlapping()
    C = 1.0
    soft = SVC(kernel="linear", C=C, tol=1e-8).fit(X, y)
    dual = soft.dual_coef_[0]
    s = dual[dual > 0].sum()
    pp, pn, a, b = closest_hull_points(X[y > 0], X[y < 0], upper=C / s)
    assert np.allclose(s * (pp - pn), soft.coef_[0], atol=1e-3)
    assert max(a.max(), b.max()) <= C / s + 1e-9


def test_primal_and_dual_qp_agree_with_sklearn():
    from svm_scratch import soft_margin_dual_qp, soft_margin_primal_qp
    X, y = _overlapping()
    C = 1.0
    soft = SVC(kernel="linear", C=C, tol=1e-8).fit(X, y)
    w_p, b_p, xi = soft_margin_primal_qp(X, y, C)
    alpha = soft_margin_dual_qp(X @ X.T, y, C)
    w_d = (alpha * y) @ X
    free = (alpha > 1e-6) & (alpha < C - 1e-6)
    b_d = np.mean(y[free] - X[free] @ w_d)
    for w, b in ((w_p, b_p), (w_d, b_d)):
        assert np.allclose(w, soft.coef_[0], atol=1e-3) and b == pytest.approx(soft.intercept_[0], abs=1e-3)
    assert 0.5 * w_p @ w_p + C * xi.sum() == pytest.approx(alpha.sum() - 0.5 * w_d @ w_d, abs=1e-4)
    assert abs(alpha @ y) < 1e-8 and alpha.min() > -1e-9 and alpha.max() < C + 1e-9


def test_dual_qp_matches_own_smo():
    from svm_scratch import soft_margin_dual_qp
    X, y = _overlapping()
    ours = KernelSVMScratch(C=1.0, kernel="linear", tol=1e-8).fit(X, y)
    alpha = soft_margin_dual_qp(X @ X.T, y, 1.0)
    assert np.allclose(alpha, ours.alpha_, atol=1e-3)
