import warnings

import numpy as np
import pytest
import torch
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from mlp_numpy import (count_parameters, init_mlp, mlp_forward, relu_interpolant, sigmoid,
                       softmax, xor_network)
from mlp_solutions import (abs_network, hat_network, square_network, torch_from_sklearn,
                           torch_parameter_count, two_class_softmax)

X_BITS = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)


def _fit(X, y, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return MLPClassifier(max_iter=50, random_state=0, **kw).fit(X, y)


def test_xor_network():
    Ws, bs = xor_network()
    assert mlp_forward(X_BITS, Ws, bs, "step", "step").ravel().tolist() == [0, 1, 1, 0]


def test_softmax_matches_torch_and_is_stable():
    z = np.random.default_rng(0).normal(size=(7, 5)) * 10
    np.testing.assert_allclose(softmax(z), torch.softmax(torch.tensor(z), 1).numpy(), atol=1e-12)
    big = softmax(np.array([[1000.0, 1000.0, 0.0]]))
    assert np.isfinite(big).all() and big[0, 0] == pytest.approx(0.5)


def test_sigmoid_stable_and_correct():
    z = np.array([-800.0, -5.0, 0.0, 5.0, 800.0])
    np.testing.assert_allclose(sigmoid(z), torch.sigmoid(torch.tensor(z)).numpy(), atol=1e-15)


def test_forward_matches_sklearn_digits():
    X, y = load_digits(return_X_y=True)
    X = X / 16
    clf = _fit(X, y, hidden_layer_sizes=(20, 15), activation="tanh")
    ours = mlp_forward(X, clf.coefs_, clf.intercepts_, hidden="tanh", output="softmax")
    np.testing.assert_allclose(ours, clf.predict_proba(X), atol=1e-12)


def test_forward_rejects_mismatched_layers():
    Ws, bs = init_mlp([3, 4, 2])
    with pytest.raises(ValueError):
        mlp_forward(np.zeros((1, 3)), Ws, bs[:1])


def test_parameter_count():
    assert count_parameters([64, 32, 10]) == 2410
    assert count_parameters([784, 256, 128, 10]) == 235_146
    assert torch_parameter_count([784, 256, 128, 10]) == 235_146
    assert torch_parameter_count([5, 3]) == count_parameters([5, 3])


def test_relu_interpolant_hits_knots_and_converges():
    knots = np.linspace(-2, 3, 9)
    Ws, bs = relu_interpolant(np.cos, knots)
    out = mlp_forward(knots.reshape(-1, 1), Ws, bs, "relu", "identity").ravel()
    np.testing.assert_allclose(out, np.cos(knots), atol=1e-12)
    x = np.linspace(0, 2 * np.pi, 2001).reshape(-1, 1)
    errs = []
    for n in [8, 16, 32, 64]:
        Ws, bs = relu_interpolant(np.sin, np.linspace(0, 2 * np.pi, n + 1))
        errs.append(np.abs(mlp_forward(x, Ws, bs, "relu", "identity").ravel() - np.sin(x.ravel())).max())
    ratios = np.array(errs[:-1]) / np.array(errs[1:])
    assert ((ratios > 3.5) & (ratios < 4.5)).all()


def test_two_class_softmax():
    rng = np.random.default_rng(1)
    z = rng.normal(size=(50, 2)) * 5
    np.testing.assert_allclose(two_class_softmax(z[:, 0], z[:, 1]), softmax(z)[:, 0], atol=1e-12)


def test_square_network():
    Ws, bs = square_network()
    rng = np.random.default_rng(2)
    P = rng.uniform(-1, 2, size=(2000, 2))
    inside = ((P >= 0) & (P <= 1)).all(axis=1)
    assert (mlp_forward(P, Ws, bs, "step", "step").ravel() == inside).all()


def test_abs_and_hat_networks():
    x = np.linspace(-3, 3, 601).reshape(-1, 1)
    Ws, bs = abs_network()
    np.testing.assert_allclose(mlp_forward(x, Ws, bs, "relu", "identity").ravel(), np.abs(x.ravel()), atol=1e-12)
    Ws, bs = hat_network()
    hat = np.maximum(0, 1 - np.abs(x.ravel()))
    np.testing.assert_allclose(mlp_forward(x, Ws, bs, "relu", "identity").ravel(), hat, atol=1e-12)


@pytest.mark.parametrize("activation", ["relu", "tanh", "logistic", "identity"])
def test_torch_port_multiclass(activation):
    X, y = load_digits(return_X_y=True)
    X = X / 16
    clf = _fit(X, y, hidden_layer_sizes=(16, 8), activation=activation)
    with torch.no_grad():
        p = torch_from_sklearn(clf)(torch.from_numpy(X)).numpy()
    np.testing.assert_allclose(p, clf.predict_proba(X), atol=1e-10)


def test_torch_port_binary():
    X, y = load_breast_cancer(return_X_y=True)
    X = StandardScaler().fit_transform(X)
    clf = _fit(X, y, hidden_layer_sizes=(10,))
    with torch.no_grad():
        p = torch_from_sklearn(clf)(torch.from_numpy(X)).numpy()
    assert p.shape == (len(X), 2)
    np.testing.assert_allclose(p, clf.predict_proba(X), atol=1e-10)
