import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from logreg_scratch import (LogisticRegressionScratch, fit_gradient_descent, fit_newton, gradient,
                            hessian, log_loss_from_logits, objective, sigmoid)
from logreg_solutions import (SoftmaxRegressionScratch, base_rate_check, fit_sgd_logistic, irls,
                              linear_probability_range, softmax_objective_and_grad)

_d = load_breast_cancer()
_Xtr, _Xte, Y_TR, Y_TE = train_test_split(_d.data, _d.target, test_size=0.25, random_state=0,
                                          stratify=_d.target)
_sc = StandardScaler().fit(_Xtr)
X_TR, X_TE = _sc.transform(_Xtr), _sc.transform(_Xte)


def test_sigmoid_stable_and_symmetric():
    z = np.array([-1000.0, -30, -1, 0, 1, 30, 1000])
    s = sigmoid(z)
    assert np.all(np.isfinite(s)) and s[0] == 0.0 and s[-1] == 1.0
    assert s + sigmoid(-z) == pytest.approx(np.ones_like(z))


def test_log_loss_matches_sklearn_and_is_stable():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 3, 200)
    y = rng.integers(0, 2, 200)
    assert log_loss_from_logits(y, z).mean() == pytest.approx(log_loss(y, sigmoid(z)))
    assert log_loss_from_logits(np.array([1.0]), np.array([-800.0]))[0] == pytest.approx(800.0)


@pytest.mark.parametrize("C", [0.1, 1.0, np.inf])
def test_gradient_and_hessian_vs_finite_differences(C):
    X = X_TR[:, :6]
    theta = np.random.default_rng(1).normal(size=7) * 0.3
    h = 1e-6
    E = np.eye(7)
    num_g = np.array([(objective(theta + h * e, X, Y_TR, C) - objective(theta - h * e, X, Y_TR, C)) / (2 * h) for e in E])
    assert gradient(theta, X, Y_TR, C) == pytest.approx(num_g, rel=1e-6, abs=1e-6)
    num_H = np.array([(gradient(theta + h * e, X, Y_TR, C) - gradient(theta - h * e, X, Y_TR, C)) / (2 * h) for e in E])
    assert hessian(theta, X, Y_TR, C) == pytest.approx(num_H, rel=1e-5, abs=1e-5)


@pytest.mark.parametrize("C", [0.01, 1.0, 100.0])
def test_newton_matches_sklearn(C):
    ours = LogisticRegressionScratch(C=C).fit(X_TR, Y_TR)
    sk = LogisticRegression(C=C, solver="newton-cholesky", tol=1e-12, max_iter=200).fit(X_TR, Y_TR)
    assert ours.coef_ == pytest.approx(sk.coef_[0], abs=1e-8)
    assert ours.intercept_ == pytest.approx(sk.intercept_[0], abs=1e-8)
    assert ours.predict_proba(X_TE) == pytest.approx(sk.predict_proba(X_TE), abs=1e-10)
    assert np.array_equal(ours.predict(X_TE), sk.predict(X_TE))


def test_lbfgs_default_agrees_with_newton():
    ours = LogisticRegressionScratch(C=1.0).fit(X_TR, Y_TR)
    sk = LogisticRegression(C=1.0, tol=1e-10, max_iter=10_000).fit(X_TR, Y_TR)
    assert ours.coef_ == pytest.approx(sk.coef_[0], abs=1e-5)


def test_gradient_descent_decreases_and_approaches_newton():
    theta_n, _ = fit_newton(X_TR, Y_TR, 1.0)
    theta_g, hist = fit_gradient_descent(X_TR, Y_TR, 1.0, n_iter=3000)
    assert all(b <= a + 1e-9 for a, b in zip(hist, hist[1:]))
    assert hist[-1] == pytest.approx(objective(theta_n, X_TR, Y_TR, 1.0), rel=1e-3)


def test_separable_weights_grow_without_penalty():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 2))
    y = (X[:, 0] + X[:, 1] > 0).astype(float)
    norms = [np.linalg.norm(fit_gradient_descent(X, y, np.inf, n_iter=k)[0][1:]) for k in (100, 1000, 5000)]
    assert norms[0] < norms[1] < norms[2]
    theta, it = fit_newton(X, y, 1.0)
    assert it < 50 and np.all(np.isfinite(theta))


def test_string_labels_and_binary_only():
    labels = np.where(Y_TR == 1, "benign", "malignant")
    m = LogisticRegressionScratch().fit(X_TR, labels)
    assert set(m.predict(X_TE)) <= {"benign", "malignant"}
    with pytest.raises(ValueError):
        LogisticRegressionScratch().fit(X_TR[:3], np.array([0, 1, 2]))


@pytest.mark.parametrize("C", [1.0, 0.01])
def test_ex1_base_rate(C):
    mean_p, mean_y = base_rate_check(X_TR, Y_TR, C)
    assert mean_p == pytest.approx(mean_y, abs=1e-8)


def test_ex2_linear_probability_leaves_unit_interval():
    lo, hi = linear_probability_range(X_TR, Y_TR)
    assert lo < 0 and hi > 1


def test_ex3_irls_equals_newton():
    X5 = X_TR[:, :5]
    assert irls(X5, Y_TR) == pytest.approx(fit_newton(X5, Y_TR, np.inf)[0], abs=1e-8)


def test_ex4_sgd_close_to_newton():
    best = objective(fit_newton(X_TR, Y_TR, 1.0)[0], X_TR, Y_TR, 1.0)
    theta = fit_sgd_logistic(X_TR, Y_TR, C=1.0, epochs=300, seed=0)
    assert objective(theta, X_TR, Y_TR, 1.0) < 1.001 * best


def test_ex5_softmax_gradient_and_sklearn_match():
    X, y = load_iris(return_X_y=True)
    X = StandardScaler().fit_transform(X)
    params = np.random.default_rng(2).normal(size=4 * 3 + 3) * 0.2
    _, g = softmax_objective_and_grad(params, X, y, 1.0, 3)
    h = 1e-6
    num = np.array([(softmax_objective_and_grad(params + h * e, X, y, 1.0, 3)[0]
                     - softmax_objective_and_grad(params - h * e, X, y, 1.0, 3)[0]) / (2 * h)
                    for e in np.eye(len(params))])
    assert g == pytest.approx(num, rel=1e-5, abs=1e-5)
    ours = SoftmaxRegressionScratch(C=1.0).fit(X, y)
    sk = LogisticRegression(C=1.0, tol=1e-12, max_iter=10_000).fit(X, y)
    assert ours.predict_proba(X) == pytest.approx(sk.predict_proba(X), abs=1e-5)
    assert ours.coef_ == pytest.approx(sk.coef_, abs=1e-4)
    assert ours.intercept_.sum() == pytest.approx(0, abs=1e-6)
