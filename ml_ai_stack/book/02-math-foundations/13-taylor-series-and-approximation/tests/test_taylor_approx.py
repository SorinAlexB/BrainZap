import math

import numpy as np
import pytest
import sympy as sp

from taylor_approx import (descent_lemma_bound, exp_lagrange_bound, exp_taylor,
                           log1p_partial_sum, logistic_grad, logistic_loss,
                           logistic_smoothness, newton_1d, quadratic_model, taylor_eval)
from taylor_approx_solutions import (cos_error_bound, cos_taylor, exp_x2y_quadratic,
                                     max_safe_step, newton_logcosh, sqrt_linear,
                                     sqrt_linear_bound, step_decreases)


@pytest.mark.parametrize("x", [-2.0, -0.3, 0.0, 0.5, 1.0, 3.0])
@pytest.mark.parametrize("n", [0, 1, 3, 6, 10])
def test_exp_taylor_within_lagrange_bound(x, n):
    assert abs(math.exp(x) - exp_taylor(x, n)) <= exp_lagrange_bound(x, n) + 1e-15


def test_taylor_eval_matches_sympy_series():
    t = sp.symbols("t")
    f = sp.sin(t) * sp.exp(t)
    a = 0.7
    derivs = [float(sp.diff(f, t, k).subs(t, a)) for k in range(6)]
    poly = sp.series(f, t, a, 6).removeO()
    for x in [0.5, 0.7, 1.0]:
        assert taylor_eval(derivs, a, x) == pytest.approx(float(poly.subs(t, x)), rel=1e-12)


def test_error_order_halving():
    a, d = 1.0, [math.sin(1.0), math.cos(1.0), -math.sin(1.0)]
    e1 = abs(math.sin(a + 0.01) - taylor_eval(d, a, a + 0.01))
    e2 = abs(math.sin(a + 0.005) - taylor_eval(d, a, a + 0.005))
    assert e1 / e2 == pytest.approx(8, rel=0.02)


def test_log1p_series_converges_inside_diverges_outside():
    assert log1p_partial_sum(0.5, 60) == pytest.approx(math.log1p(0.5), abs=1e-15)
    assert abs(log1p_partial_sum(1.0, 1000) - math.log(2)) < 1e-3
    assert abs(log1p_partial_sum(1.5, 60)) > 1e6


def test_quadratic_model_exact_for_quadratics():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(3, 3))
    A = A + A.T
    b = rng.normal(size=3)
    f = lambda v: 0.5 * v @ A @ v + b @ v
    x, h = rng.normal(size=3), rng.normal(size=3)
    assert quadratic_model(f(x), A @ x + b, A, h) == pytest.approx(f(x + h))


def test_descent_lemma_holds_for_logistic_loss():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(100, 4))
    y = np.where(rng.normal(size=100) > 0, 1.0, -1.0)
    L = logistic_smoothness(X)
    for _ in range(30):
        w = rng.normal(size=4) * 3
        g = logistic_grad(w, X, y)
        for eta in np.array([0.1, 0.5, 1.0, 1.9]) / L:
            assert logistic_loss(w - eta * g, X, y) <= descent_lemma_bound(logistic_loss(w, X, y), g, eta, L) + 1e-12


def test_logistic_grad_finite_differences():
    rng = np.random.default_rng(2)
    X, y, w = rng.normal(size=(20, 3)), np.sign(rng.normal(size=20)), rng.normal(size=3)
    num = np.array([(logistic_loss(w + e, X, y) - logistic_loss(w - e, X, y)) / 2e-6
                    for e in np.eye(3) * 1e-6])
    assert np.allclose(logistic_grad(w, X, y), num, atol=1e-8)


def test_newton_1d_quadratic_one_step():
    xs = newton_1d(lambda x: 2 * (x - 3), lambda x: 2.0, 10.0, 1)
    assert xs[-1] == pytest.approx(3.0)


def test_exercise1_cos():
    assert cos_taylor(0.5, 4) == pytest.approx(1 - 0.125 + 0.5**4 / 24)
    err = abs(math.cos(0.5) - cos_taylor(0.5, 4))
    assert err <= cos_error_bound(0.5)
    assert cos_error_bound(0.5) == pytest.approx(0.5**6 / 720)


def test_exercise2_sqrt():
    for x in [0.01, 0.1, 0.5]:
        assert abs(math.sqrt(1 + x) - sqrt_linear(x)) <= sqrt_linear_bound(x)
    assert sqrt_linear(0.1) == pytest.approx(1.05)


def test_exercise3_order_three():
    d = np.array([0.6, -0.8])
    errs = [abs(math.exp(h[0] + 2 * h[1]) - exp_x2y_quadratic(h)) for h in (0.02 * d, 0.01 * d)]
    assert errs[0] / errs[1] == pytest.approx(8, rel=0.05)


def test_exercise4_safe_step():
    A = np.array([[4.0, 1.0], [1.0, 1.0]])
    eta_max = max_safe_step(A)
    rng = np.random.default_rng(3)
    for _ in range(50):
        x = rng.normal(size=2)
        assert step_decreases(A, x, 0.99 * eta_max)
    top = np.linalg.eigh(A)[1][:, -1]
    assert not step_decreases(A, top, 1.01 * eta_max)


def test_exercise5_newton():
    good = newton_logcosh(0.5, 5)
    assert good[1] == pytest.approx(0.5 - math.sinh(1.0) / 2)
    assert abs(good[-1]) < 1e-12
    bad = newton_logcosh(1.5, 5)
    assert abs(bad[2]) > 100 or math.isinf(bad[-1])


def _cubic(v):
    x, y = v[0], v[1]
    return x**3 + 2 * x**2 * y - x * y**2 + 3 * y + 1


def test_derivative_tensor_shapes_and_values_for_a_cubic():
    import torch  # noqa: F401
    from taylor_approx import derivative_tensors
    D = derivative_tensors(_cubic, np.array([1.0, 2.0]), 4)
    assert [t.shape for t in D] == [(), (2,), (2, 2), (2, 2, 2), (2, 2, 2, 2)]
    assert np.allclose(D[1], [7.0, 1.0])
    assert np.allclose(D[2], [[14.0, 0.0], [0.0, -2.0]])
    assert np.allclose(D[3][0, 0, 0], 6.0)
    assert np.allclose(D[3], np.transpose(D[3], (1, 0, 2)))       # mixed partials commute
    assert np.allclose(D[4], 0)


def test_order_three_taylor_reproduces_a_cubic_exactly():
    import torch
    from taylor_approx import derivative_tensors, taylor_nd
    x0 = np.array([1.0, 2.0])
    D = derivative_tensors(_cubic, x0, 3)
    for delta in (np.array([0.7, -1.1]), np.array([-2.0, 3.0]), np.array([0.01, 0.0])):
        exact = float(_cubic(torch.tensor(x0 + delta)))
        assert taylor_nd(D, delta, 3) == pytest.approx(exact, abs=1e-10)
    assert abs(taylor_nd(D, np.array([0.7, -1.1]), 2) - float(_cubic(torch.tensor(x0 + np.array([0.7, -1.1]))))) > 0.1


def test_taylor_nd_matches_the_quadratic_model_at_order_two():
    import torch
    from taylor_approx import derivative_tensors, quadratic_model, taylor_nd
    f = lambda v: torch.exp(v[0]) * torch.sin(v[1]) + v[0] ** 2 * v[1]
    x0 = np.array([0.3, 1.2])
    D = derivative_tensors(f, x0, 2)
    h = np.array([0.1, -0.05])
    assert taylor_nd(D, h, 2) == pytest.approx(quadratic_model(float(D[0]), D[1], D[2], h))


def test_truncation_error_scales_like_norm_to_the_k_plus_one():
    import torch
    from taylor_approx import derivative_tensors, taylor_nd
    f = lambda v: torch.exp(v[0]) * torch.sin(v[1])
    x0 = np.array([0.3, 1.2])
    D = derivative_tensors(f, x0, 3)
    d = np.array([0.6, -0.8])
    err = lambda K, r: abs(taylor_nd(D, r * d, K) - float(f(torch.tensor(x0 + r * d))))
    assert 6.5 < err(2, 0.1) / err(2, 0.05) < 9.5
    assert 13 < err(3, 0.1) / err(3, 0.05) < 19
