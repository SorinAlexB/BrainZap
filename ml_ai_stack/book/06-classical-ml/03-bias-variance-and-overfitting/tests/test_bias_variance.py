import numpy as np
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from bias_variance import (draw_training_set, poly_fit_predict, poly_method, simulate, target,
                           train_and_test_error)
from bias_variance_solutions import (bagged_method, best_shrinkage, knn_method, pointwise_terms,
                                     shrinkage_mse)

X_EVAL = np.linspace(0.05, 0.95, 50)


@pytest.mark.parametrize("degree", [0, 1, 3, 6])
def test_poly_fit_matches_sklearn(degree):
    x, y = draw_training_set(40, 0.3, np.random.default_rng(0))
    sk = make_pipeline(PolynomialFeatures(degree), LinearRegression()).fit(x.reshape(-1, 1), y)
    assert poly_fit_predict(x, y, X_EVAL, degree) == pytest.approx(sk.predict(X_EVAL.reshape(-1, 1)), abs=1e-8)


@pytest.mark.parametrize("degree", [1, 3, 9])
def test_sample_identity_is_exact(degree):
    r = simulate(poly_method(degree), n_sims=100, seed=2)
    lhs = np.mean((r.predictions - target(X_EVAL)) ** 2)
    assert lhs == pytest.approx(r.bias2 + r.variance, rel=1e-10)


@pytest.mark.parametrize("degree", [1, 3, 5])
def test_decomposition_predicts_simulated_test_error(degree):
    r = simulate(poly_method(degree), n_sims=1000, seed=4)
    assert r.total == pytest.approx(r.test_mse, rel=0.03)


def test_bias_falls_and_variance_rises_with_degree():
    rs = [simulate(poly_method(d), n_sims=300, seed=1) for d in (1, 3, 7)]
    assert rs[0].bias2 > 10 * rs[1].bias2
    assert rs[2].variance > 5 * rs[1].variance


def test_more_data_reduces_variance_not_bias():
    small = simulate(poly_method(1), n_train=20, n_sims=300, seed=5)
    big = simulate(poly_method(1), n_train=500, n_sims=300, seed=5)
    assert big.variance < small.variance / 10
    assert big.bias2 == pytest.approx(small.bias2, rel=0.1)


def test_training_error_matches_theory_for_flexible_model():
    tr, te = train_and_test_error(9, n_train=30, n_sims=300, seed=6)
    assert tr == pytest.approx(0.09 * 20 / 30, rel=0.1)
    assert te > tr


def test_ex1_shrinkage():
    mu, sigma, n = 1.0, 3.0, 10
    c = best_shrinkage(mu, sigma, n)
    grid = np.linspace(0, 1.5, 3001)
    assert c == pytest.approx(grid[np.argmin([shrinkage_mse(g, mu, sigma, n) for g in grid])], abs=1e-3)
    assert c < 1 and shrinkage_mse(c, mu, sigma, n) < shrinkage_mse(1.0, mu, sigma, n)
    # Monte Carlo check of the MSE formula
    rng = np.random.default_rng(0)
    ybar = rng.normal(mu, sigma, (200_000, n)).mean(axis=1)
    assert np.mean((c * ybar - mu) ** 2) == pytest.approx(shrinkage_mse(c, mu, sigma, n), rel=0.02)


def test_ex2_knn_matches_sklearn_and_tradeoff():
    x, y = draw_training_set(50, 0.3, np.random.default_rng(1))
    sk = KNeighborsRegressor(n_neighbors=5).fit(x.reshape(-1, 1), y)
    assert knn_method(5)(x, y, X_EVAL) == pytest.approx(sk.predict(X_EVAL.reshape(-1, 1)))
    r1 = simulate(knn_method(1), n_train=100, n_sims=200, seed=0)
    r50 = simulate(knn_method(50), n_train=100, n_sims=200, seed=0)
    assert r1.variance == pytest.approx(0.09, rel=0.15)
    assert r50.bias2 > 10 * r1.bias2 and r50.variance < r1.variance / 4


def test_ex3_variance_largest_at_edges():
    r = simulate(poly_method(9), n_sims=300, seed=0)
    b2, var = pointwise_terms(r, X_EVAL)
    assert np.mean(b2) == pytest.approx(r.bias2) and np.mean(var) == pytest.approx(r.variance)
    assert min(var[0], var[-1]) > 10 * np.median(var)


def test_ex4_bagging_helps_unstable_method_only():
    nn = simulate(knn_method(1), n_train=60, n_sims=150, seed=3)
    nn_bag = simulate(bagged_method(knn_method(1), 25), n_train=60, n_sims=150, seed=3)
    assert nn_bag.variance < 0.7 * nn.variance
    p5 = simulate(poly_method(5), n_train=60, n_sims=150, seed=3)
    p5_bag = simulate(bagged_method(poly_method(5), 25), n_train=60, n_sims=150, seed=3)
    assert p5_bag.variance > 0.9 * p5.variance
