import warnings

import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Perceptron as SkPerceptron

from perceptron_scratch import Perceptron, heaviside, mistake_bound, sign_perceptron_epochs
from perceptron_solutions import (bound_holds, gate_weights, ovr_perceptron, ovr_predict,
                                  same_mistakes_for_any_lr, xor_features)

X_BITS = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])


def test_heaviside_at_zero_is_one():
    assert heaviside(np.array([-1e-9, 0.0, 2.0])).tolist() == [0, 1, 1]


@pytest.mark.parametrize("target", [[0, 0, 0, 1], [0, 1, 1, 1], [1, 1, 1, 0], [1, 0, 0, 0]])
def test_learns_separable_gates(target):
    y = np.array(target)
    p = Perceptron(2).fit(X_BITS, y)
    assert p.mistakes_per_epoch[-1] == 0
    assert (p.predict(X_BITS) == y).all()


def test_and_trace_matches_readme():
    p = Perceptron(2).fit(X_BITS, np.array([0, 0, 0, 1]))
    assert p.w.tolist() == [2.0, 1.0] and p.b == -3.0
    assert p.mistakes_per_epoch == [2, 3, 3, 2, 1, 0]


def test_xor_never_converges():
    p = Perceptron(2).fit(X_BITS, np.array([0, 1, 1, 0]), max_epochs=200)
    assert min(p.mistakes_per_epoch) > 0


@pytest.mark.parametrize("epochs", [1, 2, 3, 10])
def test_matches_sklearn_binary(epochs):
    X, s = load_iris(return_X_y=True)
    rng = np.random.default_rng(0)
    for cls in range(3):
        y = (s == cls).astype(int)
        idx = rng.permutation(len(y))
        w, b = sign_perceptron_epochs(X[idx], 2 * y[idx] - 1, epochs)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            sk = SkPerceptron(max_iter=epochs, tol=None, shuffle=False, eta0=1.0).fit(X[idx], y[idx])
        np.testing.assert_allclose(sk.coef_[0], w, atol=1e-9)
        assert sk.intercept_[0] == pytest.approx(b)


def test_mistake_bound_requires_separator():
    with pytest.raises(ValueError):
        mistake_bound(X_BITS, np.array([-1, 1, 1, -1]), np.array([1.0, 1.0]), -1.0)


def test_gate_weights():
    truth = {"AND": [0, 0, 0, 1], "OR": [0, 1, 1, 1], "NAND": [1, 1, 1, 0], "NOR": [1, 0, 0, 0]}
    for name, (w, b) in gate_weights().items():
        assert heaviside(X_BITS @ w + b).tolist() == truth[name]


def test_learning_rate_invariance():
    X, s = load_iris(return_X_y=True)
    assert same_mistakes_for_any_lr(X[:, 2:4], (s == 0).astype(int), [0.25, 0.5, 4.0])
    assert same_mistakes_for_any_lr(X_BITS, np.array([0, 0, 0, 1]), [0.25, 7.0, 0.5])


def test_ovr_matches_sklearn():
    X, y = load_iris(return_X_y=True)
    W, B = ovr_perceptron(X, y, epochs=5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        sk = SkPerceptron(max_iter=5, tol=None, shuffle=False, eta0=1.0).fit(X, y)
    np.testing.assert_allclose(W, sk.coef_, atol=1e-9)
    np.testing.assert_allclose(B, sk.intercept_, atol=1e-9)
    assert (ovr_predict(X, W, B) == sk.predict(X)).all()


def test_xor_features_make_it_separable():
    y = np.array([0, 1, 1, 0])
    p = Perceptron(3).fit(xor_features(X_BITS), y)
    assert p.mistakes_per_epoch[-1] == 0
    assert (p.predict(xor_features(X_BITS)) == y).all()


@pytest.mark.parametrize("margin", [0.3, 0.1, 0.03])
def test_novikoff_bound_holds(margin):
    for seed in range(15):
        mistakes, bound = bound_holds(60, margin, seed)
        assert mistakes <= bound
