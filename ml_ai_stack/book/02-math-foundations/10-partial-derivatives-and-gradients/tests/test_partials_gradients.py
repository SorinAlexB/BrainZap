import math

import numpy as np
import pytest
import sympy as sp
import torch

from partials_gradients import (directional_derivative, mse_grad, mse_loss,
                                numerical_gradient, partial_derivative,
                                steepest_direction)
from partials_gradients_solutions import (complex_step_gradient, counterexample_f,
                                          diagonal_quotient, ellipse_tangent_check,
                                          exercise1_f, exercise1_grad, exercise2,
                                          logistic_grad, logistic_loss)


def quad(v):
    x, y = v
    return x**2 + 3 * x * y


def test_partial_derivative_matches_hand_result():
    assert partial_derivative(quad, [1.0, 2.0], 0) == pytest.approx(8.0, abs=1e-7)
    assert partial_derivative(quad, [1.0, 2.0], 1) == pytest.approx(3.0, abs=1e-7)


def test_numerical_gradient_matches_sympy_at_random_points():
    xs = sp.symbols("x0:3")
    expr = sp.sin(xs[0]) * xs[1] ** 2 + sp.exp(xs[2] * xs[0]) - xs[1] * xs[2] ** 3
    f = sp.lambdify([xs], expr, "math")
    grad = sp.lambdify([xs], [sp.diff(expr, v) for v in xs], "math")
    rng = np.random.default_rng(0)
    for _ in range(20):
        p = rng.uniform(-1.5, 1.5, size=3)
        assert np.allclose(numerical_gradient(f, p), grad(list(p)), atol=1e-6)


def test_directional_derivative_equals_grad_dot_u():
    rng = np.random.default_rng(1)
    p = np.array([1.0, 2.0])
    g = numerical_gradient(quad, p)
    for _ in range(20):
        u = rng.normal(size=2)
        assert directional_derivative(quad, p, u) == pytest.approx(g @ (u / np.linalg.norm(u)), abs=1e-6)


def test_directional_derivative_rejects_zero_direction():
    with pytest.raises(ValueError):
        directional_derivative(quad, [1.0, 2.0], [0.0, 0.0])


def test_steepest_direction_is_normalized_gradient():
    p = np.array([1.0, 2.0])
    best = steepest_direction(quad, p)
    unit = np.array([8.0, 3.0]) / math.sqrt(73)
    assert np.linalg.norm(best - unit) < 2e-3  # within the 0.1 degree grid


def test_mse_grad_matches_finite_differences_and_torch():
    rng = np.random.default_rng(2)
    X, y, w = rng.normal(size=(30, 4)), rng.normal(size=30), rng.normal(size=4)
    g = mse_grad(w, X, y)
    assert np.allclose(g, numerical_gradient(lambda v: mse_loss(v, X, y), w), atol=1e-6)
    wt = torch.tensor(w, requires_grad=True)
    torch.mean((torch.from_numpy(X) @ wt - torch.from_numpy(y)) ** 2).backward()
    assert np.allclose(g, wt.grad.numpy(), atol=1e-12)


def test_mse_grad_is_zero_at_least_squares_solution():
    rng = np.random.default_rng(3)
    X, y = rng.normal(size=(40, 3)), rng.normal(size=40)
    w_star = np.linalg.lstsq(X, y, rcond=None)[0]
    assert np.allclose(mse_grad(w_star, X, y), 0, atol=1e-12)


def test_exercise1():
    p = np.array([1.0, -1.0, 0.5])
    assert np.allclose(exercise1_grad(p), numerical_gradient(exercise1_f, p), atol=1e-7)


def test_exercise2():
    d, u, rate = exercise2()
    assert d == pytest.approx(4.4)
    assert np.allclose(u, np.array([1, 2]) / math.sqrt(5))
    assert rate == pytest.approx(math.sqrt(20))
    f = lambda v: v[0] ** 2 + 2 * v[1] ** 2
    assert directional_derivative(f, [1.0, 1.0], [3, 4]) == pytest.approx(4.4, abs=1e-7)


def test_exercise3_tangent_perpendicular():
    tangent, dot = ellipse_tangent_check()
    assert np.allclose(tangent, [-2.0, 1.0])
    assert dot == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("y", [0, 1])
def test_exercise4_logistic_grad(y):
    rng = np.random.default_rng(4)
    w, x = rng.normal(size=3), rng.normal(size=3)
    num = numerical_gradient(lambda v: logistic_loss(v, x, y), w)
    assert np.allclose(logistic_grad(w, x, y), num, atol=1e-7)


def test_exercise5_counterexample():
    assert partial_derivative(counterexample_f, [0.0, 0.0], 0) == 0.0
    assert partial_derivative(counterexample_f, [0.0, 0.0], 1) == 0.0
    for t in [1e-1, 1e-3, 1e-6]:
        assert diagonal_quotient(t) == pytest.approx(1 / (2 * t))


def test_exercise6_complex_step_is_near_exact():
    def g(v):
        x, y, z = v
        return x**2 * y + np.exp(y * z)
    p = np.array([1.0, 0.5, -2.0])
    exact = np.array([2 * p[0] * p[1], p[0] ** 2 + p[2] * math.exp(p[1] * p[2]),
                      p[1] * math.exp(p[1] * p[2])])
    assert np.max(np.abs(complex_step_gradient(g, p) - exact)) < 1e-15
