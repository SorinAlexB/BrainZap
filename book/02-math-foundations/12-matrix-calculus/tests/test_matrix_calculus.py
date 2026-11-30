import numpy as np
import pytest
import torch
from sklearn.linear_model import Ridge

from matrix_calculus import (IDENTITIES, check_identity, least_squares_normal_equations,
                             linear_layer_backward, numerical_grad)
from matrix_calculus_solutions import (batch_cross_entropy, batch_cross_entropy_grad,
                                       covariance_mle, gaussian_loglik,
                                       gaussian_loglik_grad, quadratic_grad,
                                       quadratic_minimizer, ridge_grad, trace_xtxa_grad)


@pytest.mark.parametrize("ident", IDENTITIES, ids=[i["name"] for i in IDENTITIES])
def test_identity_matches_finite_differences(ident):
    for seed in range(4):
        assert check_identity(ident, seed) < 1e-6


@pytest.mark.parametrize("ident", IDENTITIES, ids=[i["name"] for i in IDENTITIES])
def test_identity_matches_torch_autograd(ident):
    """Re-implement each f in torch and compare its autograd gradient."""
    torch_f = {
        "a^T x": lambda V, a: a @ V,
        "x^T A x": lambda V, A: V @ A @ V,
        "||A x - b||^2": lambda V, A, b: ((A @ V - b) ** 2).sum(),
        "a^T X b": lambda V, a, b: a @ V @ b,
        "tr(A X)": lambda V, A: torch.trace(A @ V),
        "tr(A X B)": lambda V, A, B: torch.trace(A @ V @ B),
        "tr(X^T A X)": lambda V, A: torch.trace(V.T @ A @ V),
        "||X||_F^2": lambda V: (V ** 2).sum(),
        "||X W - Y||_F^2 (in W)": lambda V, X, Y: ((X @ V - Y) ** 2).sum(),
        "log |det X|": lambda V: torch.linalg.slogdet(V)[1],
        "a^T X^-1 b": lambda V, a, b: a @ torch.linalg.solve(V, b),
        "logsumexp(z)": lambda V: torch.logsumexp(V, 0),
        "-y . log softmax(z)": lambda V, y: -(y * torch.log_softmax(V, 0)).sum(),
    }[ident["name"]]
    rng = np.random.default_rng(11)
    args = ident["inputs"](rng)
    V = args.pop("V")
    Vt = torch.tensor(V, requires_grad=True)
    torch_f(Vt, **{k: torch.tensor(v) for k, v in args.items()}).backward()
    assert np.allclose(Vt.grad.numpy(), ident["grad"](V, **args), atol=1e-10)


def test_numerical_grad_does_not_modify_input():
    X = np.arange(6.0).reshape(2, 3)
    before = X.copy()
    numerical_grad(lambda M: np.sum(M ** 3), X)
    assert np.array_equal(X, before)


def test_linear_layer_backward_matches_torch():
    rng = np.random.default_rng(3)
    X, W, b = rng.normal(size=(7, 4)), rng.normal(size=(3, 4)), rng.normal(size=3)
    Xt = torch.tensor(X, requires_grad=True)
    Wt = torch.tensor(W, requires_grad=True)
    bt = torch.tensor(b, requires_grad=True)
    Y = torch.nn.functional.linear(Xt, Wt, bt)
    Y.retain_grad()
    torch.sin(Y).sum().backward()
    dX, dW, db = linear_layer_backward(X, W, Y.grad.numpy())
    assert np.allclose(dX, Xt.grad.numpy())
    assert np.allclose(dW, Wt.grad.numpy())
    assert np.allclose(db, bt.grad.numpy())


def test_normal_equations_match_lstsq_and_sklearn():
    rng = np.random.default_rng(4)
    X, y = rng.normal(size=(60, 5)), rng.normal(size=60)
    assert np.allclose(least_squares_normal_equations(X, y), np.linalg.lstsq(X, y, rcond=None)[0])
    assert np.allclose(least_squares_normal_equations(X, y, 3.0),
                       Ridge(alpha=3.0, fit_intercept=False).fit(X, y).coef_)


def test_exercise1_quadratic():
    rng = np.random.default_rng(5)
    M = rng.normal(size=(4, 4))
    A, b = M @ M.T + np.eye(4), rng.normal(size=4)
    f = lambda x: x @ A @ x + b @ x + 2.0
    x = rng.normal(size=4)
    assert np.allclose(quadratic_grad(x, A, b), numerical_grad(f, x), atol=1e-6)
    xs = quadratic_minimizer(A, b)
    assert np.allclose(quadratic_grad(xs, A, b), 0, atol=1e-12)
    for _ in range(10):
        assert f(xs) <= f(xs + 0.1 * rng.normal(size=4))


def test_exercise2_trace():
    rng = np.random.default_rng(6)
    X, A = rng.normal(size=(5, 3)), rng.normal(size=(3, 3))
    num = numerical_grad(lambda M: np.trace(M.T @ M @ A), X)
    assert np.allclose(trace_xtxa_grad(X, A), num, atol=1e-6)


def test_exercise3_ridge():
    rng = np.random.default_rng(7)
    X, y, lam = rng.normal(size=(40, 3)), rng.normal(size=40), 2.5
    f = lambda w: np.sum((X @ w - y) ** 2) + lam * np.sum(w ** 2)
    w = rng.normal(size=3)
    assert np.allclose(ridge_grad(w, X, y, lam), numerical_grad(f, w), atol=1e-5)
    w_sk = Ridge(alpha=lam, fit_intercept=False).fit(X, y).coef_
    assert np.allclose(ridge_grad(w_sk, X, y, lam), 0, atol=1e-8)


def test_exercise4_batch_cross_entropy():
    rng = np.random.default_rng(8)
    Z, labels = rng.normal(size=(6, 4)), np.array([0, 3, 1, 1, 2, 0])
    Zt = torch.tensor(Z, requires_grad=True)
    lt = torch.nn.functional.cross_entropy(Zt, torch.tensor(labels))
    lt.backward()
    assert batch_cross_entropy(Z, labels) == pytest.approx(lt.item())
    assert np.allclose(batch_cross_entropy_grad(Z, labels), Zt.grad.numpy())
    assert np.allclose(batch_cross_entropy_grad(Z, labels).sum(axis=1), 0)


def test_exercise5_gaussian_covariance():
    rng = np.random.default_rng(9)
    mu = np.array([1.0, -1.0, 0.5])
    X = rng.multivariate_normal(mu, [[2, 0.5, 0], [0.5, 1, 0.2], [0, 0.2, 0.5]], size=200)
    M = rng.normal(size=(3, 3))
    Sigma = M @ M.T + np.eye(3)
    num = numerical_grad(lambda S: gaussian_loglik(S, X, mu), Sigma, h=1e-5)
    assert np.allclose(gaussian_loglik_grad(Sigma, X, mu), num, rtol=1e-5, atol=1e-5)
    S_hat = covariance_mle(X, mu)
    assert np.allclose(gaussian_loglik_grad(S_hat, X, mu), 0, atol=1e-8)
    D = X - mu
    assert np.allclose(S_hat, D.T @ D / len(X))
    assert gaussian_loglik(S_hat, X, mu) > gaussian_loglik(Sigma, X, mu)


def test_jacobian_of_Ax_wrt_A_matches_autograd_and_kron():
    from matrix_calculus import jacobian_Ax_wrt_A
    r = np.random.default_rng(1)
    A, x = r.normal(size=(3, 4)), r.normal(size=4)
    T = jacobian_Ax_wrt_A(x, 3)
    auto = torch.autograd.functional.jacobian(lambda M: M @ torch.tensor(x), torch.tensor(A)).numpy()
    assert T.shape == (3, 3, 4) and np.allclose(T, auto)
    assert np.allclose(T.reshape(3, 12), np.kron(np.eye(3), x[None, :]))


def test_jacobian_of_gram_matrix_matches_autograd_and_finite_differences():
    from matrix_calculus import jacobian_gram_wrt_R
    r = np.random.default_rng(2)
    R = r.normal(size=(5, 3))
    T = jacobian_gram_wrt_R(R)
    auto = torch.autograd.functional.jacobian(lambda M: M.T @ M, torch.tensor(R)).numpy()
    assert T.shape == (3, 3, 5, 3) and np.allclose(T, auto)
    h = 1e-6
    E = np.zeros_like(R)
    E[2, 1] = h
    fd = ((R + E).T @ (R + E) - (R - E).T @ (R - E)) / (2 * h)
    assert np.allclose(T[:, :, 2, 1], fd, atol=1e-6)


def test_contracting_the_tensor_equals_the_scalar_gradient():
    from matrix_calculus import contract_with_upstream, jacobian_gram_wrt_R
    r = np.random.default_rng(3)
    R, G = r.normal(size=(6, 4)), r.normal(size=(4, 4))
    grad = contract_with_upstream(G, jacobian_gram_wrt_R(R))
    assert np.allclose(grad, R @ (G + G.T))
    assert np.allclose(grad, numerical_grad(lambda M: np.sum(G * (M.T @ M)), R), atol=1e-5)


def test_weighted_residual_and_determinant_gradients():
    from matrix_calculus import det_grad, weighted_residual_grad
    r = np.random.default_rng(4)
    M = r.normal(size=(5, 5))
    W = M @ M.T + np.eye(5)
    A, x, s = r.normal(size=(5, 3)), r.normal(size=5), r.normal(size=3)
    f = lambda v: (x - A @ v) @ W @ (x - A @ v)
    assert np.allclose(weighted_residual_grad(x, A, W, s), numerical_grad(f, s), atol=1e-5)
    X = r.normal(size=(4, 4))
    assert np.allclose(det_grad(X), numerical_grad(np.linalg.det, X), atol=1e-6)
    # d log|det X| = X^-T, as in the table
    assert np.allclose(det_grad(X) / np.linalg.det(X), np.linalg.inv(X).T)
