import math

import numpy as np
import pytest
from scipy.stats import norm
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from learning_setup import (MajorityClassifier, MeanRegressor, PolynomialRegressor,
                            bayes_error_two_gaussians, make_sine_data, make_two_gaussians, mse,
                            standard_error, train_test_split_scratch, zero_one_loss)
from learning_setup_solutions import (average_train_mse_linear_truth, bayes_error_by_gap,
                                      optimism, risk_of_true_function, stratified_split,
                                      n_test_for_margin)


def test_split_is_a_partition_and_keeps_rows_aligned():
    x = np.arange(101)
    y = x * 10
    x_tr, x_te, y_tr, y_te = train_test_split_scratch(x, y, test_size=0.2, seed=3)
    assert len(x_te) == math.ceil(0.2 * 101) == 21
    assert sorted(np.concatenate([x_tr, x_te]).tolist()) == list(range(101))
    assert np.array_equal(y_tr, x_tr * 10) and np.array_equal(y_te, x_te * 10)


def test_split_rejects_bad_input():
    with pytest.raises(ValueError):
        train_test_split_scratch(np.arange(3), np.arange(4))
    with pytest.raises(ValueError):
        train_test_split_scratch(np.arange(3), test_size=1.5)


def test_losses():
    assert mse([1, 2, 3], [1, 2, 5]) == pytest.approx(4 / 3)
    assert zero_one_loss([0, 1, 1, 0], [0, 0, 1, 1]) == 0.5


def test_baselines_match_sklearn_dummies():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 2))
    y = rng.normal(size=50)
    assert MeanRegressor().fit(X, y).predict(X[:3]) == pytest.approx(DummyRegressor().fit(X, y).predict(X[:3]))
    labels = np.array([2, 0, 2, 1, 0, 2, 0])          # tie between 0 and 2 at three each
    assert MajorityClassifier().fit(labels, labels).label_ == DummyClassifier().fit(
        labels.reshape(-1, 1), labels).predict([[0]])[0] == 0


@pytest.mark.parametrize("degree", [0, 1, 2, 3, 5])
def test_polynomial_matches_sklearn(degree):
    x, y = make_sine_data(60, seed=4)
    ours = PolynomialRegressor(degree).fit(x, y).predict(x)
    sk = make_pipeline(PolynomialFeatures(degree), LinearRegression()).fit(x.reshape(-1, 1), y)
    assert ours == pytest.approx(sk.predict(x.reshape(-1, 1)), abs=1e-8)


def test_training_error_never_increases_with_degree():
    x, y = make_sine_data(30, seed=2)
    errs = [mse(y, PolynomialRegressor(d).fit(x, y).predict(x)) for d in range(8)]
    assert all(b <= a + 1e-12 for a, b in zip(errs, errs[1:]))


def test_standard_error_formula():
    l = np.array([1.0, 2.0, 3.0, 4.0])
    assert standard_error(l) == pytest.approx(np.std(l, ddof=1) / 2)
    with pytest.raises(ValueError):
        standard_error([1.0])


def test_bayes_error_matches_scipy_and_simulation():
    assert bayes_error_two_gaussians(0, 2, 1) == pytest.approx(norm.cdf(-1))
    assert bayes_error_two_gaussians(3, 0, 2) == pytest.approx(norm.cdf(-0.75))
    x, y = make_two_gaussians(200_000, seed=1)
    assert zero_one_loss(y, (x > 1).astype(int)) == pytest.approx(norm.cdf(-1), abs=0.005)


def test_ex1_noise_floor():
    assert risk_of_true_function(0.5) == pytest.approx(0.25, rel=0.01)


def test_ex2_bayes_error_by_gap():
    errs = bayes_error_by_gap([0.0, 1.0, 2.0, 4.0])
    assert errs[0] == pytest.approx(0.5)
    assert all(b < a for a, b in zip(errs, errs[1:]))


def test_ex3_stratified_split():
    y = np.array([0] * 950 + [1] * 50)
    tr, te = stratified_split(y, test_size=0.2, seed=0)
    assert len(np.intersect1d(tr, te)) == 0 and len(tr) + len(te) == 1000
    assert (y[te] == 1).sum() == 10 and (y[te] == 0).sum() == 190


def test_ex4_margin():
    m = n_test_for_margin(0.9, 0.01)
    assert m == 3458
    assert 1.96 * math.sqrt(0.9 * 0.1 / m) <= 0.01 < 1.96 * math.sqrt(0.9 * 0.1 / (m - 1))


@pytest.mark.parametrize("degree", [1, 3])
def test_ex5_train_mse_formula(degree):
    n, p = 20, degree + 1
    got = average_train_mse_linear_truth(n, degree, sims=3000, seed=1)
    assert got == pytest.approx((n - p) / n, rel=0.04)


def test_ex5_optimism_grows():
    o3, o5, o8 = optimism(3, sims=150), optimism(5, sims=150), optimism(8, sims=150)
    assert 0 < o3 < o5 < o8
