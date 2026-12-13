import numpy as np
import pytest
import torch
import torch.nn.functional as F

from backprop_manual import (backward, forward, init_two_layer, numerical_gradient, relative_error,
                             tiny_backward, tiny_forward, tiny_loss, tiny_params, train_two_layer, predict)
from backprop_solutions import (backward3, backward_l2, forward3, loss_l2, residual_block_backward,
                                sigmoid_bce_dz, sigmoid_mse_dz, tiny_grads_for_label)


def _torch_tiny(y):
    p = tiny_params()
    t = {k: torch.tensor(v, dtype=torch.float64, requires_grad=True) for k, v in p.items() if k not in ("x", "y")}
    x = torch.tensor(p["x"])
    y_hat = torch.sigmoid(torch.sigmoid(x @ t["W1"] + t["b1"]) @ t["w2"] + t["b2"])
    loss = F.binary_cross_entropy(y_hat, torch.tensor(float(y), dtype=torch.float64))
    loss.backward()
    return loss.item(), {k: v.grad.numpy() for k, v in t.items()}


def test_worked_example_numbers():
    p = tiny_params()
    c = tiny_forward(p)
    g = tiny_backward(p, c)
    np.testing.assert_allclose(c["z1"], [0.0, -0.8], atol=1e-12)
    assert c["z2"] == pytest.approx(0.3950, abs=5e-5)
    assert c["y_hat"] == pytest.approx(0.5975, abs=5e-5)
    assert c["loss"] == pytest.approx(0.5150, abs=5e-5)
    assert g["dz2"] == pytest.approx(-0.4025, abs=5e-5)
    np.testing.assert_allclose(g["dW1"], [[-0.0352, 0.0215], [0.0704, -0.0431]], atol=5e-5)
    np.testing.assert_allclose(g["dw2"], [-0.2013, -0.1248], atol=5e-5)


def test_worked_example_matches_torch_autograd():
    loss, tg = _torch_tiny(1.0)
    p = tiny_params()
    g = tiny_backward(p, tiny_forward(p))
    assert loss == pytest.approx(tiny_loss(p), abs=1e-14)
    for k in ["W1", "b1", "w2", "b2"]:
        np.testing.assert_allclose(g["d" + k], tg[k], atol=1e-14)


def test_input_gradient_matches_finite_difference():
    p = tiny_params()
    g = tiny_backward(p, tiny_forward(p))
    assert relative_error(numerical_gradient(lambda: tiny_loss(p), p["x"]), g["dx"]) < 1e-8


def test_one_step_reduces_loss():
    p = tiny_params()
    g = tiny_backward(p, tiny_forward(p))
    q = dict(p)
    for k in ["W1", "b1", "w2", "b2"]:
        q[k] = p[k] - g["d" + k]
    assert tiny_loss(q) == pytest.approx(0.3187, abs=5e-5)


@pytest.mark.parametrize("act", ["sigmoid", "tanh", "relu"])
def test_batch_backward_matches_torch(act):
    rng = np.random.default_rng(3)
    X, y = rng.normal(size=(17, 6)), rng.integers(0, 4, size=17)
    params = init_two_layer(6, 5, 4, seed=2)
    _, c = forward(params, X, y, act)
    ours = backward(params, c, act)
    tp = {k: torch.tensor(v, requires_grad=True) for k, v in params.items()}
    phi = {"sigmoid": torch.sigmoid, "tanh": torch.tanh, "relu": torch.relu}[act]
    F.cross_entropy(phi(torch.tensor(X) @ tp["W1"] + tp["b1"]) @ tp["W2"] + tp["b2"], torch.tensor(y)).backward()
    for k in params:
        np.testing.assert_allclose(ours[k], tp[k].grad.numpy(), atol=1e-12)


def test_unknown_activation():
    with pytest.raises(ValueError):
        forward(init_two_layer(2, 2, 2), np.zeros((1, 2)), np.array([0]), "swish")


def test_training_learns_digits():
    from sklearn.datasets import load_digits
    X, y = load_digits(return_X_y=True)
    params, hist = train_two_layer(X[:1000] / 16, y[:1000], epochs=10)
    assert hist[-1] < hist[0] / 3
    assert (predict(params, X[1000:] / 16) == y[1000:]).mean() > 0.9


@pytest.mark.parametrize("label", [0.0, 1.0])
def test_tiny_grads_for_label(label):
    _, tg = _torch_tiny(label)
    g = tiny_grads_for_label(label)
    for k in ["W1", "b1", "w2", "b2"]:
        np.testing.assert_allclose(g["d" + k], tg[k], atol=1e-14)
    if label == 0.0:
        assert g["dz2"] == pytest.approx(0.5975, abs=5e-5)
        np.testing.assert_allclose(g["dW1"], [[0.0523, -0.0320], [-0.1046, 0.0639]], atol=5e-5)


def test_sigmoid_mse_vs_bce():
    for z in [-3.0, 0.2, 4.0]:
        zt = torch.tensor(z, dtype=torch.float64, requires_grad=True)
        (0.5 * (torch.sigmoid(zt) - 1.0) ** 2).backward()
        assert sigmoid_mse_dz(z, 1.0) == pytest.approx(zt.grad.item(), abs=1e-14)
    assert abs(sigmoid_mse_dz(-10, 1.0)) < 1e-4
    assert sigmoid_bce_dz(-10, 1.0) == pytest.approx(-1.0, abs=1e-4)


def test_backward_l2():
    rng = np.random.default_rng(4)
    X, y = rng.normal(size=(9, 4)), rng.integers(0, 3, size=9)
    params = init_two_layer(4, 6, 3, seed=5)
    params["b1"] += 0.3
    _, c = forward(params, X, y, "tanh")
    g = backward_l2(params, c, 0.1, "tanh")
    for k in params:
        num = numerical_gradient(lambda: loss_l2(params, X, y, 0.1, "tanh"), params[k])
        assert relative_error(num, g[k]) < 1e-7


def test_three_layer_matches_torch():
    rng = np.random.default_rng(6)
    X, y = rng.normal(size=(12, 5)), rng.integers(0, 3, size=12)
    params = {"W1": rng.normal(size=(5, 7)), "b1": rng.normal(size=7), "W2": rng.normal(size=(7, 6)),
              "b2": rng.normal(size=6), "W3": rng.normal(size=(6, 3)), "b3": rng.normal(size=3)}
    loss, c = forward3(params, X, y)
    g = backward3(params, c)
    t = {k: torch.tensor(v, requires_grad=True) for k, v in params.items()}
    h = torch.relu(torch.relu(torch.tensor(X) @ t["W1"] + t["b1"]) @ t["W2"] + t["b2"])
    tl = F.cross_entropy(h @ t["W3"] + t["b3"], torch.tensor(y))
    tl.backward()
    assert loss == pytest.approx(tl.item(), abs=1e-12)
    for k in params:
        np.testing.assert_allclose(g[k], t[k].grad.numpy(), atol=1e-12)


def test_residual_block_backward():
    rng = np.random.default_rng(7)
    H1, W, b, dH2 = rng.normal(size=(5, 4)), rng.normal(size=(4, 4)), rng.normal(size=4), rng.normal(size=(5, 4))
    dH1, dW, db = residual_block_backward(H1, W, b, dH2)
    t = [torch.tensor(a, requires_grad=True) for a in (H1, W, b)]
    out = torch.relu(t[0] @ t[1] + t[2]) + t[0]
    out.backward(torch.tensor(dH2))
    for ours, tt in zip((dH1, dW, db), t):
        np.testing.assert_allclose(ours, tt.grad.numpy(), atol=1e-12)
