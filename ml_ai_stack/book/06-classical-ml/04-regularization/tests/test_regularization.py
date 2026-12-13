import numpy as np
import pytest
from sklearn.datasets import load_diabetes
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.preprocessing import StandardScaler

from regularization_scratch import (elastic_net_cd, lasso_alpha_max, lasso_cd, lasso_kkt_violation,
                                    lasso_path, ridge_closed_form, ridge_svd, soft_threshold)
from regularization_solutions import (grouping_demo, lasso_ista, orthonormal_solutions,
                                      ridge_df, ridge_duplicate_split)

_d = load_diabetes()
X = StandardScaler().fit_transform(_d.data)
Y = _d.target
N = len(Y)


@pytest.mark.parametrize("alpha", [0.01, 1.0, 10.0, 1000.0])
def test_ridge_matches_sklearn(alpha):
    sk = Ridge(alpha=alpha).fit(X, Y)
    for f in (ridge_closed_form, ridge_svd):
        w, b = f(X, Y, alpha)
        assert w == pytest.approx(sk.coef_, abs=1e-9)
        assert b == pytest.approx(sk.intercept_, abs=1e-9)


def test_ridge_alpha_zero_is_least_squares():
    w, _ = ridge_closed_form(X, Y, 0.0)
    A = np.column_stack([np.ones(N), X])
    assert w == pytest.approx(np.linalg.lstsq(A, Y, rcond=None)[0][1:], abs=1e-8)


def test_soft_threshold():
    assert soft_threshold(np.array([-3.0, -0.5, 0.0, 0.7, 2.0]), 1.0) == pytest.approx([-2, 0, 0, 0, 1])
    assert soft_threshold(5.0, 0.0) == 5.0


@pytest.mark.parametrize("alpha", [0.05, 0.5, 2.0, 10.0, 30.0])
def test_lasso_matches_sklearn(alpha):
    sk = Lasso(alpha=alpha, tol=1e-12, max_iter=100_000).fit(X, Y)
    w, b, _ = lasso_cd(X, Y, alpha)
    assert w == pytest.approx(sk.coef_, abs=1e-7)
    assert b == pytest.approx(sk.intercept_, abs=1e-7)
    assert np.array_equal(w == 0, sk.coef_ == 0)


@pytest.mark.parametrize("alpha,l1_ratio", [(1.0, 0.5), (0.1, 0.9), (2.0, 0.1)])
def test_elastic_net_matches_sklearn(alpha, l1_ratio):
    sk = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, tol=1e-12, max_iter=100_000).fit(X, Y)
    w, b, _ = elastic_net_cd(X, Y, alpha, l1_ratio=l1_ratio)
    assert w == pytest.approx(sk.coef_, abs=1e-7)


def test_elastic_net_l1_ratio_zero_is_ridge_times_n():
    w, _, _ = elastic_net_cd(X, Y, 0.1, l1_ratio=0.0)
    assert w == pytest.approx(Ridge(alpha=0.1 * N).fit(X, Y).coef_, abs=1e-7)


def test_alpha_max_boundary():
    a = lasso_alpha_max(X, Y)
    assert np.all(lasso_cd(X, Y, a * 1.0001)[0] == 0)
    assert np.any(lasso_cd(X, Y, a * 0.99)[0] != 0)


def test_kkt_certifies_solution_and_rejects_others():
    w, _, _ = lasso_cd(X, Y, 1.0)
    assert lasso_kkt_violation(X, Y, w, 1.0) < 1e-8
    assert lasso_kkt_violation(X, Y, w * 0.9, 1.0) > 1e-3


def test_lasso_path_sparsity_grows_with_alpha():
    alphas = np.geomspace(40, 0.05, 15)
    path = lasso_path(X, Y, alphas)
    counts = (path != 0).sum(axis=1)
    assert counts[0] <= 2 and counts[-1] >= 9
    sk = Lasso(alpha=alphas[-1], tol=1e-12, max_iter=100_000).fit(X, Y)
    assert path[-1] == pytest.approx(sk.coef_, abs=1e-6)


def test_ex1_duplicate_split():
    w = ridge_duplicate_split(X, Y, 2, 1.0)
    assert w[2] == pytest.approx(w[-1])
    w_one, _ = ridge_closed_form(X, Y, 1.0)
    assert 0.4 * w_one[2] < w[2] < w_one[2]


def test_ex2_orthonormal():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(100, 4))
    Q, _ = np.linalg.qr(A - A.mean(0))   # columns of Q span centred vectors, so they are centred too
    Xo = Q * np.sqrt(100)
    assert np.allclose(Xo.mean(0), 0, atol=1e-10) and np.allclose(Xo.T @ Xo, 100 * np.eye(4))
    y = Xo @ np.array([1.0, -0.2, 0.05, 2.0]) + rng.normal(0, 0.5, 100)
    las, rid = orthonormal_solutions(Xo, y, 0.3)
    assert las == pytest.approx(lasso_cd(Xo, y, 0.3)[0], abs=1e-9)
    assert rid == pytest.approx(ridge_closed_form(Xo, y, 0.3)[0], abs=1e-9)


def test_ex3_grouping():
    w_lasso, w_enet = grouping_demo()
    assert min(abs(w_lasso[0]), abs(w_lasso[1])) < 0.3 * max(abs(w_lasso[0]), abs(w_lasso[1]))
    assert w_enet[0] == pytest.approx(w_enet[1], rel=0.1)


def test_ex4_ridge_df():
    assert ridge_df(X, 0.0) == pytest.approx(10)
    dfs = [ridge_df(X, a) for a in (0.1, 10, 100, 1000)]
    assert all(b < a for a, b in zip(dfs, dfs[1:]))
    assert ridge_df(X, 253.0) == pytest.approx(5, abs=0.01)


def test_ex5_ista_reaches_cd_solution():
    w_cd, _, _ = lasso_cd(X, Y, 1.0)
    assert lasso_ista(X, Y, 1.0, n_iter=1000) == pytest.approx(w_cd, abs=1e-6)
    assert np.abs(lasso_ista(X, Y, 1.0, n_iter=30) - w_cd).max() > 1e-3   # 30 steps is not enough
