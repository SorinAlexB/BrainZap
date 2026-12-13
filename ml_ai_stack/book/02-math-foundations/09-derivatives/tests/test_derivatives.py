import math

import numpy as np
import pytest
import sympy as sp
import torch

from derivatives_scratch import (EPS, best_step, central_diff, check_derivative, error_order,
                                 forward_diff, relu, relu_prime, second_diff, sigmoid,
                                 sigmoid_prime, softplus, tanh_prime)
from derivatives_solutions import (f1, f1_prime, g1, g1_prime, h1, h1_prime, k1, k1_prime,
                                   minimize_penalized_loss, neg_log_one_minus_sigmoid_prime,
                                   newton, one_sided_derivatives, penalized_loss,
                                   penalized_loss_prime, penalized_loss_second, richardson)


def test_difference_quotients_on_a_quadratic():
    # ((3 + h)^2 - 9)/h = 6 + h exactly in exact arithmetic
    for h in [1.0, 0.5, 0.25]:
        assert forward_diff(lambda x: x * x, 3.0, h) == pytest.approx(6 + h, rel=1e-14)
    # the central difference is exact for any quadratic
    assert central_diff(lambda x: 2 * x * x - 5 * x + 1, 1.5, 0.5) == pytest.approx(4 * 1.5 - 5, rel=1e-14)
    assert second_diff(lambda x: 2 * x * x - 5 * x + 1, 0.3, 0.25) == pytest.approx(4.0, rel=1e-12)


def test_error_orders_are_one_and_two():
    hs = np.array([1e-1, 1e-2, 1e-3, 1e-4])
    for f, df, x in [(np.sin, np.cos, 1.0), (np.exp, np.exp, 0.5), (np.log, lambda t: 1 / t, 2.0)]:
        ef = [abs(forward_diff(f, x, h) - df(x)) for h in hs]
        ec = [abs(central_diff(f, x, h) - df(x)) for h in hs]
        assert error_order(hs, ef) == pytest.approx(1.0, abs=0.05)
        assert error_order(hs, ec) == pytest.approx(2.0, abs=0.05)


def test_leading_error_terms_match_taylor():
    h = 1e-3
    assert forward_diff(np.sin, 1.0, h) - math.cos(1) == pytest.approx(-math.sin(1) * h / 2, rel=1e-3)
    assert central_diff(np.sin, 1.0, h) - math.cos(1) == pytest.approx(-math.cos(1) * h**2 / 6, rel=1e-3)


def test_best_step_formulas_and_u_shape():
    assert best_step("forward") == pytest.approx(2 * math.sqrt(EPS))
    assert best_step("central") == pytest.approx((3 * EPS) ** (1 / 3))
    with pytest.raises(ValueError):
        best_step("backward")
    hs = 10.0 ** -np.arange(1, 13)
    errs = np.array([abs(central_diff(np.sin, 1.0, h) - math.cos(1)) for h in hs])
    k = int(np.argmin(errs))
    assert 1e-6 <= hs[k] <= 1e-4                       # best central step near 1e-5
    assert errs[k] < 1e-10
    assert errs[-1] > 1e3 * errs[k]                    # h = 1e-12 is far worse


def test_hand_derivatives_match_autograd():
    z = torch.linspace(-30, 30, 241, dtype=torch.float64, requires_grad=True)
    for f_np, d_np, f_t in [(sigmoid, sigmoid_prime, torch.sigmoid),
                            (np.tanh, tanh_prime, torch.tanh),
                            # threshold=100: torch otherwise switches to the identity above z = 20
                            (softplus, sigmoid, lambda t: torch.nn.functional.softplus(t, threshold=100))]:
        if z.grad is not None:
            z.grad = None
        f_t(z).sum().backward()
        # atol: for large |z| both sides compute 1 - (something near 1) and differ by about eps
        assert np.allclose(z.grad.numpy(), d_np(z.detach().numpy()), rtol=1e-12, atol=1e-15)
        assert np.allclose(f_np(z.detach().numpy()), f_t(z).detach().numpy(), rtol=1e-12, atol=1e-300)


def test_relu_and_its_derivative_follow_pytorch_at_zero():
    z = torch.tensor([-2.0, 0.0, 3.0], dtype=torch.float64, requires_grad=True)
    torch.relu(z).sum().backward()
    assert np.array_equal(relu_prime(z.detach().numpy()), z.grad.numpy())
    assert np.array_equal(relu(np.array([-2.0, 0.0, 3.0])), [0.0, 0.0, 3.0])


def test_sigmoid_derivative_symbolic_and_max():
    zs = sp.symbols("z")
    s = 1 / (1 + sp.exp(-zs))
    assert sp.simplify(sp.diff(s, zs) - s * (1 - s)) == 0
    grid = np.linspace(-10, 10, 2001)
    assert sigmoid_prime(grid).max() == pytest.approx(0.25)
    assert sigmoid_prime(0.0) == 0.25


def test_check_derivative_flags_a_wrong_formula():
    xs = np.linspace(-3, 3, 13) + 0.05
    assert check_derivative(np.sin, np.cos, xs) < 1e-9
    assert check_derivative(np.sin, lambda x: -np.cos(x), xs) > 0.5


def test_line_through_origin_minimum():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    y = np.array([2.1, 3.9, 6.2, 7.8])
    w = (x @ y) / (x @ x)
    mse = lambda v: np.mean((v * x - y) ** 2)
    assert abs(central_diff(mse, w)) < 1e-9
    assert w == pytest.approx(np.linalg.lstsq(x[:, None], y, rcond=None)[0][0])
    assert second_diff(mse, w) == pytest.approx(2 * np.mean(x**2), rel=1e-6)


# ---- exercises ----

def test_exercise1_by_hand():
    xs = np.linspace(-2, 2, 9) + 0.1
    for f, df in [(f1, f1_prime), (g1, g1_prime), (h1, h1_prime)]:
        assert check_derivative(f, df, xs) < 1e-8
    assert check_derivative(k1, k1_prime, np.linspace(0.0, 3.0, 7)) < 1e-8
    x = sp.symbols("x")
    assert sp.simplify(sp.diff(sp.exp(x) / (1 + x**2), x) - sp.exp(x) * (x - 1) ** 2 / (1 + x**2) ** 2) == 0


def test_exercise2_activation_derivatives():
    zs = np.linspace(-5, 5, 41) + 0.01
    loss = lambda z: -np.log(1 - sigmoid(z))        # naive form, accurate enough for |z| <= 5
    assert check_derivative(loss, neg_log_one_minus_sigmoid_prime, zs) < 1e-8
    assert check_derivative(softplus, sigmoid, np.linspace(-20, 20, 81)) < 1e-9
    assert np.allclose(loss(zs), softplus(zs), rtol=1e-12)
    z = sp.symbols("z")
    s = 1 / (1 + sp.exp(-z))
    assert sp.simplify(sp.diff(-sp.log(1 - s), z) - s) == 0
    a = (sp.exp(z) - sp.exp(-z)) / (sp.exp(z) + sp.exp(-z))
    assert sp.simplify(sp.diff(a, z) - (1 - a**2)) == 0


def test_exercise3_richardson_is_fourth_order():
    hs = np.array([1e-1, 5e-2, 2e-2, 1e-2])
    errs = [abs(richardson(np.sin, 1.0, h) - math.cos(1)) for h in hs]
    assert error_order(hs, errs) == pytest.approx(4.0, abs=0.1)
    assert abs(richardson(np.sin, 1.0, 1e-3) - math.cos(1)) < 1e-12
    assert abs(richardson(np.exp, 0.3, 1e-3) - math.exp(0.3)) < 1e-12


def test_exercise4_one_sided():
    assert one_sided_derivatives(abs, 0.0) == (1.0, -1.0)
    assert one_sided_derivatives(lambda t: max(t, 0.0), 0.0) == (1.0, 0.0)
    fwd, bwd = one_sided_derivatives(lambda t: t * abs(t), 0.0, 1e-6)
    assert fwd == pytest.approx(1e-6) and bwd == pytest.approx(1e-6)
    assert central_diff(lambda t: max(t, 0.0), 0.0) == pytest.approx(0.5)


def test_exercise5_newton():
    it = newton(lambda t: t * t - 2, lambda t: 2 * t, 1.0, 6)
    errs = [abs(t - math.sqrt(2)) for t in it]
    assert errs[4] < 1e-11 and errs[5] <= 4.5e-16
    for k in range(1, 4):                                  # e_{k+1} = e_k^2 / (2 x_k)
        assert errs[k + 1] == pytest.approx(errs[k] ** 2 / (2 * it[k]), rel=1e-3)
    w = minimize_penalized_loss()
    assert abs(penalized_loss_prime(w)) < 1e-10
    assert penalized_loss_second(w) > 0
    assert check_derivative(penalized_loss, penalized_loss_prime, [0.5, 1.0, 2.0, 3.0]) < 1e-8
    assert check_derivative(penalized_loss_prime, penalized_loss_second, [0.5, 1.0, 2.0, 3.0]) < 1e-8
    assert penalized_loss(w) < min(penalized_loss(w - 0.01), penalized_loss(w + 0.01))
    with pytest.raises(ZeroDivisionError):
        newton(lambda t: t * t + 1, lambda t: 2 * t, 0.0, 1)
