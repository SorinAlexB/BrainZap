import math

import numpy as np
import pytest
import torch
from torch.autograd.functional import hessian, jacobian

from chain_jacobians import (classify_stationary_point, mlp_backward, mlp_forward,
                             numerical_hessian, numerical_jacobian, polar_jacobian,
                             polar_to_cartesian)
from chain_jacobians_solutions import (chain_cost, exercise1_f, exercise1_jacobian,
                                       exercise2_dfdt, exercise3_f,
                                       exercise3_stationary_points,
                                       mlp_batch_loss_and_grads, softmax, softmax_jacobian)


def _params(seed=0, d=3, p=4):
    rng = np.random.default_rng(seed)
    return {"W1": rng.normal(size=(p, d)), "b1": rng.normal(size=p),
            "w2": rng.normal(size=p), "b2": 0.3}


def test_jacobian_of_linear_map_is_the_matrix():
    rng = np.random.default_rng(0)
    A, b = rng.normal(size=(4, 3)), rng.normal(size=4)
    assert np.allclose(numerical_jacobian(lambda x: A @ x + b, rng.normal(size=3)), A, atol=1e-8)


def test_polar_jacobian_and_determinant():
    v = np.array([1.7, 0.9])
    assert np.allclose(numerical_jacobian(polar_to_cartesian, v), polar_jacobian(v), atol=1e-8)
    assert np.linalg.det(polar_jacobian(v)) == pytest.approx(1.7)


def test_numerical_jacobian_matches_torch():
    def ft(t):
        return torch.stack([t[0] * torch.exp(t[1]), torch.sin(t[0] * t[2]), t[1] ** 3])
    def fn(x):
        return np.array([x[0] * np.exp(x[1]), np.sin(x[0] * x[2]), x[1] ** 3])
    x = np.array([0.3, -0.7, 1.2])
    assert np.allclose(numerical_jacobian(fn, x), jacobian(ft, torch.tensor(x)).numpy(), atol=1e-8)


def test_chain_rule_product_random_compositions():
    rng = np.random.default_rng(1)
    A, B = rng.normal(size=(3, 4)), rng.normal(size=(2, 3))
    f = lambda x: np.tanh(A @ x)
    g = lambda u: np.sin(B @ u)
    for _ in range(5):
        x = rng.normal(size=4)
        lhs = numerical_jacobian(lambda v: g(f(v)), x)
        rhs = numerical_jacobian(g, f(x)) @ numerical_jacobian(f, x)
        assert np.allclose(lhs, rhs, atol=1e-6)


def test_numerical_hessian_matches_torch_and_is_symmetric():
    def ft(t):
        return t[0] ** 2 * t[1] + torch.exp(t[0] * t[2]) - t[1] * t[2] ** 2
    def fn(x):
        return x[0] ** 2 * x[1] + np.exp(x[0] * x[2]) - x[1] * x[2] ** 2
    x = np.array([0.4, 1.1, -0.6])
    H = numerical_hessian(fn, x)
    assert np.allclose(H, H.T)
    assert np.allclose(H, hessian(ft, torch.tensor(x)).numpy(), atol=1e-6)


@pytest.mark.parametrize("H,kind", [
    (np.diag([2.0, 3.0]), "minimum"), (np.diag([-1.0, -4.0]), "maximum"),
    (np.diag([2.0, -2.0]), "saddle"), (np.diag([0.0, 2.0]), "inconclusive")])
def test_classify_stationary_point(H, kind):
    assert classify_stationary_point(H) == kind


def test_mlp_backward_matches_torch():
    params = _params()
    x, y = np.array([0.5, -1.0, 2.0]), 1.5
    loss, cache = mlp_forward(params, x, y)
    grads = mlp_backward(params, cache)
    tp = {k: torch.tensor(np.asarray(v, dtype=float), requires_grad=True) for k, v in params.items()}
    out = tp["w2"] @ torch.tanh(tp["W1"] @ torch.tensor(x) + tp["b1"]) + tp["b2"]
    lt = (out - y) ** 2
    lt.backward()
    assert lt.item() == pytest.approx(loss)
    for k in params:
        assert np.allclose(tp[k].grad.numpy(), grads[k], atol=1e-12)


def test_exercise1():
    v = np.array([1.3, -0.4])
    assert np.allclose(exercise1_jacobian(v), numerical_jacobian(exercise1_f, v), atol=1e-8)


def test_exercise2():
    for t in [-1.0, 0.0, 0.7, 2.0]:
        h = 1e-6
        num = ((t + h) ** 2 * math.exp(t + h) - (t - h) ** 2 * math.exp(t - h)) / (2 * h)
        assert exercise2_dfdt(t) == pytest.approx(num, rel=1e-7, abs=1e-8)


def test_exercise3():
    pts = exercise3_stationary_points()
    assert dict(pts) == {(1.0, 1.0): "minimum", (-1.0, 1.0): "saddle"}
    for point, kind in pts:
        g = numerical_jacobian(exercise3_f, point)
        assert np.allclose(g, 0, atol=1e-8)
        assert classify_stationary_point(numerical_hessian(exercise3_f, point), tol=1e-4) == kind


def test_exercise4_softmax_jacobian():
    z = np.array([1.0, -0.5, 2.0, 0.3])
    J = softmax_jacobian(z)
    assert np.allclose(J, numerical_jacobian(softmax, z), atol=1e-8)
    assert np.allclose(J.sum(axis=0), 0, atol=1e-15)
    zt = torch.tensor(z)
    assert np.allclose(J, jacobian(lambda t: torch.softmax(t, 0), zt).numpy(), atol=1e-12)


def test_exercise5_batch_backprop():
    params = _params(seed=5)
    rng = np.random.default_rng(6)
    X, y = rng.normal(size=(8, 3)), rng.normal(size=8)
    loss, grads = mlp_batch_loss_and_grads(params, X, y)
    tp = {k: torch.tensor(np.asarray(v, dtype=float), requires_grad=True) for k, v in params.items()}
    out = torch.tanh(torch.tensor(X) @ tp["W1"].T + tp["b1"]) @ tp["w2"] + tp["b2"]
    lt = torch.mean((out - torch.tensor(y)) ** 2)
    lt.backward()
    assert loss == pytest.approx(lt.item())
    for k in params:
        assert np.allclose(grads[k], tp[k].grad.numpy(), atol=1e-12)
    # one-example batch agrees with the single-example backward pass
    l1, g1 = mlp_batch_loss_and_grads(params, X[:1], y[:1])
    l2, cache = mlp_forward(params, X[0], y[0])
    assert l1 == pytest.approx(l2)
    assert np.allclose(g1["W1"], mlp_backward(params, cache)["W1"])


def test_exercise6_chain_cost():
    shapes = [(1, 1000), (1000, 1000), (1000, 1000)]
    assert chain_cost(shapes, "left") == 2_000_000
    assert chain_cost(shapes, "right") == 1_001_000_000
    with pytest.raises(ValueError):
        chain_cost([(1, 2), (3, 4)], "left")
