import numpy as np
import pytest
import torch
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from gd_scratch import (best_fixed_lr, gd_contraction, gradient_descent, heavy_ball_params,
                        momentum_descent, mse_and_grad, quadratic, steps_to_tolerance)
from gd_scratch_solutions import (exercise1, fit_logistic_gd, gd_backtracking, measured_steps,
                                  predicted_steps, rosenbrock, rosenbrock_grad,
                                  sgd_linear_regression)


def test_one_dimensional_error_factor():
    for lr in [0.1, 0.3, 0.9]:
        path = gradient_descent(lambda x: 2 * (x - 3), [0.0], lr, 10)
        assert np.allclose(path[:, 0] - 3, -3 * (1 - 2 * lr) ** np.arange(11))


def test_threshold_two_over_L():
    A = quadratic([1.0, 10.0], angle=0.4)
    x0 = np.array([1.0, 1.0])
    ok = gradient_descent(lambda x: A @ x, x0, 0.199, 5000)
    bad = gradient_descent(lambda x: A @ x, x0, 0.201, 5000)
    assert np.linalg.norm(ok[-1]) < 1e-8
    assert not np.isfinite(bad[-1]).all() or np.linalg.norm(bad[-1]) > 1e6


def test_contraction_and_best_lr():
    A = quadratic([2.0, 8.0], angle=1.0)
    assert np.allclose(np.linalg.eigvalsh(A), [2.0, 8.0])
    assert best_fixed_lr(A) == pytest.approx(0.2)
    assert gd_contraction(A, 0.2) == pytest.approx(0.6)          # (kappa-1)/(kappa+1), kappa=4
    lrs = np.linspace(0.01, 0.24, 200)
    assert gd_contraction(A, 0.2) <= min(gd_contraction(A, lr) for lr in lrs) + 1e-12


def test_momentum_beats_gd_on_ill_conditioned_quadratic():
    A = quadratic([1.0, 100.0], angle=0.3)
    b = np.array([1.0, -1.0])
    xs = np.linalg.solve(A, b)
    g = lambda x: A @ x - b
    gd = steps_to_tolerance(gradient_descent(g, [3.0, 3.0], best_fixed_lr(A), 5000), xs, 1e-6)
    lr, beta = heavy_ball_params(A)
    hb = steps_to_tolerance(momentum_descent(g, [3.0, 3.0], lr, beta, 5000), xs, 1e-6)
    assert hb is not None and gd is not None and hb * 4 < gd


def test_momentum_with_beta_zero_is_gd():
    g = lambda x: np.array([2 * x[0], 6 * x[1]])
    assert np.allclose(momentum_descent(g, [1.0, 1.0], 0.1, 0.0, 30),
                       gradient_descent(g, [1.0, 1.0], 0.1, 30))


def test_momentum_matches_torch_sgd():
    A = quadratic([1.0, 20.0], angle=0.7)
    x0 = np.array([2.0, -1.0])
    xt = torch.tensor(x0, requires_grad=True)
    opt = torch.optim.SGD([xt], lr=0.03, momentum=0.8)
    path = [x0.copy()]
    for _ in range(50):
        opt.zero_grad()
        (0.5 * xt @ torch.tensor(A) @ xt).backward()
        opt.step()
        path.append(xt.detach().numpy().copy())
    assert np.allclose(np.array(path), momentum_descent(lambda x: A @ x, x0, 0.03, 0.8, 50))


def test_gd_solves_least_squares():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(100, 3)), rng.normal(size=100)
    L = np.linalg.eigvalsh(2 / 100 * X.T @ X).max()
    w = gradient_descent(lambda w: mse_and_grad(w, X, y)[1], np.zeros(3), 1 / L, 10_000, tol=1e-12)[-1]
    assert np.allclose(w, np.linalg.lstsq(X, y, rcond=None)[0], atol=1e-9)


def test_exercise1():
    one, limit = exercise1()
    grad = lambda x: 10 * x - 4
    assert gradient_descent(grad, [7.0], one, 1)[-1, 0] == pytest.approx(0.4)
    assert abs(gradient_descent(grad, [7.0], 0.99 * limit, 3000)[-1, 0] - 0.4) < 1e-6
    assert abs(gradient_descent(grad, [7.0], 1.01 * limit, 3000)[-1, 0]) > 1e6


@pytest.mark.parametrize("kappa", [10.0, 100.0])
def test_exercise2_predicted_steps(kappa):
    assert predicted_steps(kappa, 1e-6) == measured_steps(kappa, 1e-6)


def test_exercise3_backtracking_rosenbrock():
    path = gd_backtracking(rosenbrock, rosenbrock_grad, [-1.2, 1.0], 20_000)
    assert np.linalg.norm(path[-1] - np.array([1.0, 1.0])) < 1e-3
    vals = [rosenbrock(p) for p in path]
    assert all(b <= a for a, b in zip(vals, vals[1:]))         # monotone by construction


def test_exercise4_logistic_matches_sklearn():
    X, y = load_breast_cancer(return_X_y=True)
    X = StandardScaler().fit_transform(X)
    lam = 0.01
    w, b = fit_logistic_gd(X, y, lam, 20_000)
    sk = LogisticRegression(C=1 / (len(y) * lam), tol=1e-10, max_iter=10_000).fit(X, y)
    assert np.allclose(w, sk.coef_[0], atol=1e-4)
    assert b == pytest.approx(sk.intercept_[0], abs=1e-4)


def test_exercise5_sgd_decay_helps():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(500, 3))
    y = X @ np.array([1.0, -2.0, 0.5]) + 0.5 * rng.normal(size=500)
    w_star = np.linalg.lstsq(X, y, rcond=None)[0]
    const = sgd_linear_regression(X, y, 0.05, 10, 30, seed=0)
    decay = sgd_linear_regression(X, y, 0.05, 10, 30, seed=0, decay=True)
    assert np.linalg.norm(const - w_star) < 0.2
    assert np.linalg.norm(decay - w_star) < np.linalg.norm(const - w_star)


def test_bold_driver_never_increases_the_loss_and_recovers_from_a_huge_step():
    from gd_scratch import gd_adaptive
    A = quadratic([1.0, 100.0], angle=np.pi / 5)
    b = np.array([1.0, 2.0])
    f = lambda x: 0.5 * x @ A @ x - b @ x
    grad = lambda x: A @ x - b
    path, vals, lrs, rejected = gd_adaptive(f, grad, np.array([5.0, -3.0]), lr0=1.0, steps=800)
    assert np.all(np.diff(vals) <= 0)
    assert rejected > 0 and lrs[0] == 1.0
    assert np.allclose(path[-1], np.linalg.solve(A, b), atol=1e-6)
    fixed = gradient_descent(grad, np.array([5.0, -3.0]), 1.0, 40)
    assert np.abs(fixed[-1]).max() > 1e6 or not np.isfinite(fixed[-1]).all()


def test_bold_driver_grows_a_too_small_step():
    from gd_scratch import gd_adaptive
    f = lambda x: 0.5 * x @ x
    _, vals, lrs, rejected = gd_adaptive(f, lambda x: x, np.array([4.0, 4.0]), lr0=1e-4, steps=60)
    assert rejected == 0 and lrs[-1] > 100 * lrs[0]
    assert np.all(np.diff(vals) <= 0)


def test_diagonal_preconditioner_reduces_the_condition_number_and_the_step_count():
    from gd_scratch import preconditioned_gd, preconditioned_spectrum
    S = np.diag([1.0, 100.0])
    A = S @ np.array([[1.0, 0.5], [0.5, 1.0]]) @ S
    b = np.array([1.0, 50.0])
    x_star = np.linalg.solve(A, b)
    P = np.diag(A)
    ev = preconditioned_spectrum(A, P)
    assert ev.max() / ev.min() == pytest.approx(3.0)
    assert ev.max() / ev.min() < np.linalg.cond(A) / 1000
    # same eigenvalues as P^-1 A computed directly
    assert np.allclose(np.sort(np.linalg.eigvals(np.diag(1 / P) @ A).real), ev)
    pre = preconditioned_gd(A, b, 1 / P, 2 / (ev.min() + ev.max()), 200)
    assert steps_to_tolerance(pre, x_star, 1e-6) < 30
    plain = preconditioned_gd(A, b, np.ones(2), best_fixed_lr(A), 200)
    assert steps_to_tolerance(plain, x_star, 1e-6) is None


def test_feature_standardization_equals_diagonal_preconditioning():
    from gd_scratch import preconditioned_spectrum
    r = np.random.default_rng(0)
    X = r.normal(size=(300, 3)) * np.array([1.0, 50.0, 0.1])
    H = X.T @ X / 300
    Xs = X / np.sqrt((X**2).mean(axis=0))
    ev = preconditioned_spectrum(H, np.diag(H))
    assert ev.max() / ev.min() == pytest.approx(np.linalg.cond(Xs.T @ Xs / 300))
