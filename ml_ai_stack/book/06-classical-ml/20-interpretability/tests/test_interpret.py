from itertools import permutations

import numpy as np
import pytest
from sklearn.datasets import make_friedman1
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import partial_dependence as sk_pd
from sklearn.inspection import permutation_importance as sk_perm
from sklearn.linear_model import LinearRegression

from interpret_scratch import (all_coalition_values, coalition_value, ice_curves, linear_shapley,
                               partial_dependence, permutation_importance, quantile_grid,
                               shapley_by_orderings, shapley_exact, shapley_from_values,
                               shapley_sampled)
from interpret_solutions import (efficiency_gap, group_shapley, ice_heterogeneity,
                                 noise_importance_train_vs_test, shapley_weight_total)


@pytest.fixture(scope="module")
def forest_data():
    X, y = make_friedman1(n_samples=500, n_features=7, noise=1.0, random_state=0)
    forest = RandomForestRegressor(n_estimators=30, min_samples_leaf=3, random_state=0).fit(X[:300], y[:300])
    return forest, X[:300], y[:300], X[300:], y[300:]


def f5(Z):
    return 3 * Z[:, 0] + 2 * Z[:, 1] + Z[:, 0] * Z[:, 1] + Z[:, 2] * Z[:, 3]


def test_worked_example_by_hand():
    f2 = lambda Z: 3 * Z[:, 0] + 2 * Z[:, 1] + Z[:, 0] * Z[:, 1]
    assert np.allclose(shapley_exact(f2, np.array([1.0, 2.0]), np.zeros((1, 2))), [4.0, 5.0])


def test_subset_formula_equals_orderings():
    rng = np.random.default_rng(0)
    bg, x = rng.normal(size=(6, 5)), rng.normal(size=5)
    assert np.allclose(shapley_exact(f5, x, bg), shapley_by_orderings(f5, x, bg), atol=1e-12)


def test_brute_force_from_definition():
    """Independent check: average marginal contribution over all orderings, written out here."""
    rng = np.random.default_rng(3)
    bg, x = rng.normal(size=(4, 4)), rng.normal(size=4)
    d = 4
    phi = np.zeros(d)
    orders = list(permutations(range(d)))
    for order in orders:
        seen = []
        for j in order:
            phi[j] += coalition_value(f5, x, bg, seen + [j]) - coalition_value(f5, x, bg, seen)
            seen.append(j)
    assert np.allclose(phi / len(orders), shapley_exact(f5, x, bg))


def test_efficiency_dummy_symmetry():
    rng = np.random.default_rng(1)
    bg, x = rng.normal(size=(5, 5)), rng.normal(size=5)
    phi = shapley_exact(f5, x, bg)
    assert phi.sum() == pytest.approx(f5(x[None])[0] - f5(bg).mean())
    assert phi[4] == pytest.approx(0.0, abs=1e-12)          # feature 4 is unused
    sym = lambda Z: Z[:, 0] ** 2 + Z[:, 1] ** 2             # features 0 and 1 are interchangeable
    bg2 = np.zeros((1, 2))
    p = shapley_exact(sym, np.array([1.5, 1.5]), bg2)
    assert p[0] == pytest.approx(p[1])


def test_linearity():
    rng = np.random.default_rng(2)
    bg, x = rng.normal(size=(5, 3)), rng.normal(size=3)
    f = lambda Z: Z[:, 0] * Z[:, 1]
    g = lambda Z: np.sin(Z[:, 2]) + Z[:, 0]
    both = shapley_exact(lambda Z: f(Z) + g(Z), x, bg)
    assert np.allclose(both, shapley_exact(f, x, bg) + shapley_exact(g, x, bg))


def test_linear_closed_form_matches_enumeration_and_sklearn():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(100, 4))
    y = X @ np.array([1.0, -2.0, 0.5, 3.0]) + 0.1 * rng.normal(size=100)
    lr = LinearRegression().fit(X, y)
    bg, x = X[:8], X[10]
    assert np.allclose(shapley_exact(lr.predict, x, bg), linear_shapley(lr.coef_, x, bg))


def test_interaction_split_equally():
    prod = lambda Z: Z[:, 0] * Z[:, 1]
    phi = shapley_exact(prod, np.array([2.0, 3.0]), np.zeros((1, 2)))
    assert np.allclose(phi, [3.0, 3.0])


def test_sampled_is_unbiased_and_converges():
    rng = np.random.default_rng(0)
    bg, x = rng.normal(size=(6, 5)), rng.normal(size=5)
    exact = shapley_exact(f5, x, bg)
    err_small = np.abs(shapley_sampled(f5, x, bg, n_orderings=20, seed=0) - exact).max()
    err_big = np.abs(shapley_sampled(f5, x, bg, n_orderings=4000, seed=0) - exact).max()
    assert err_big < 0.05 and err_big < err_small
    # every sampled ordering satisfies efficiency exactly
    assert shapley_sampled(f5, x, bg, n_orderings=7, seed=1).sum() == pytest.approx(exact.sum())


def test_coalition_table_endpoints():
    rng = np.random.default_rng(5)
    bg, x = rng.normal(size=(6, 3)), rng.normal(size=3)
    f = lambda Z: Z[:, 0] ** 2 - Z[:, 1] * Z[:, 2]
    v = all_coalition_values(f, x, bg)
    assert len(v) == 8
    assert v[frozenset()] == pytest.approx(f(bg).mean())
    assert v[frozenset({0, 1, 2})] == pytest.approx(f(x[None])[0])
    assert shapley_from_values(v, 3).sum() == pytest.approx(v[frozenset({0, 1, 2})] - v[frozenset()])


def test_permutation_importance_known_model():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 3))
    y = 2 * X[:, 0]
    pred = lambda Z: 2 * Z[:, 0]                      # perfect model
    imp, sd = permutation_importance(pred, X, y, n_repeats=20, seed=0)
    assert imp[1] == 0 and imp[2] == 0 and sd[1] == 0
    assert imp[0] == pytest.approx(2 * 4 * 1.0, rel=0.25)     # E[(2(x - x'))^2] = 8 Var(x)


def test_permutation_importance_group_and_sklearn(forest_data):
    forest, Xtr, ytr, Xte, yte = forest_data
    ours, _ = permutation_importance(forest.predict, Xte, yte, n_repeats=15, seed=0)
    sk = sk_perm(forest, Xte, yte, n_repeats=15, random_state=0, scoring="neg_mean_squared_error")
    assert np.argmax(ours) == np.argmax(sk.importances_mean)
    assert set(np.argsort(-ours)[:5]) == set(np.argsort(-sk.importances_mean)[:5])
    assert np.allclose(ours, sk.importances_mean, atol=1.5)
    # a group of all columns destroys the model more than any one column
    whole, _ = permutation_importance(forest.predict, Xte, yte, groups=[list(range(7))], n_repeats=5, seed=0)
    assert whole[0] > ours.max()


def test_partial_dependence_matches_sklearn_and_ice_mean(forest_data):
    forest, Xtr, *_ = forest_data
    res = sk_pd(forest, Xtr, features=[3], grid_resolution=5, method="brute", kind="average")
    grid = res["grid_values"][0]
    ours = partial_dependence(forest.predict, Xtr, 3, grid)
    assert np.allclose(ours, res["average"][0])
    assert np.allclose(ours, ice_curves(forest.predict, Xtr, 3, grid).mean(axis=0))
    assert ice_curves(forest.predict, Xtr, 3, grid).shape == (len(Xtr), 5)


def test_quantile_grid():
    g = quantile_grid(np.arange(101.0), n_points=3, trim=0.1)
    assert np.allclose(g, [10, 50, 90])


# ---- exercise solutions ----------------------------------------------------------------------

def test_exercise_efficiency_gap():
    rng = np.random.default_rng(0)
    assert abs(efficiency_gap(f5, rng.normal(size=5), rng.normal(size=(5, 5)))) < 1e-10


def test_exercise_noise_importance_train_vs_test():
    train, test = noise_importance_train_vs_test(seed=0)
    assert train > 5 * abs(test) and train > 0.3


def test_exercise_ice_heterogeneity_detects_interaction():
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.uniform(-1, 1, 300), rng.choice([-1.0, 1.0], 300)])
    grid = np.linspace(-0.8, 0.8, 5)
    inter = lambda Z: Z[:, 0] * Z[:, 1]
    additive = lambda Z: Z[:, 0] + Z[:, 1]
    assert np.abs(partial_dependence(inter, X, 0, grid)).max() < 0.2     # PD nearly flat
    assert ice_heterogeneity(inter, X, 0, grid)[-1] > 1.0
    assert ice_heterogeneity(additive, X, 0, grid).max() == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("d", [1, 2, 5, 9])
def test_exercise_weights_sum_to_one(d):
    assert shapley_weight_total(d) == pytest.approx(1.0)


def test_exercise_group_shapley():
    rng = np.random.default_rng(0)
    bg, x = rng.normal(size=(5, 5)), rng.normal(size=5)
    singles = shapley_exact(f5, x, bg)
    groups = [[0, 1], [2, 3], [4]]
    gv = group_shapley(f5, x, bg, groups)
    assert gv.sum() == pytest.approx(singles.sum())
    # the interactions of f5 sit inside groups, so group values are sums of member values
    assert np.allclose(gv, [singles[0] + singles[1], singles[2] + singles[3], singles[4]])
    w = np.array([1.0, -2.0, 0.5, 0.0, 3.0])
    lin = lambda Z: Z @ w
    assert np.allclose(group_shapley(lin, x, bg, [[0, 4], [1, 2, 3]]),
                       [linear_shapley(w, x, bg)[[0, 4]].sum(), linear_shapley(w, x, bg)[[1, 2, 3]].sum()])
