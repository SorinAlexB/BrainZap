import numpy as np
import pytest
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

from linreg_scratch import (LinearRegressionScratch, add_intercept, back_substitution,
                            fit_gradient_descent, fit_lstsq, fit_normal_equations, fit_qr,
                            max_stable_learning_rate, mse_gradient, mse_loss, r2_score_scratch)
from linreg_solutions import (fit_minibatch_sgd, householder_qr, min_norm_solution,
                              residual_sum, simple_regression)

X_DIA, Y_DIA = load_diabetes(return_X_y=True)


def house_data(n=200, seed=0):
    rng = np.random.default_rng(seed)
    size, rooms = rng.normal(100, 30, n), rng.normal(3, 1, n)
    price = 50 + 2.0 * size + 10 * rooms + rng.normal(0, 20, n)
    return np.column_stack([size, rooms]), price


def test_worked_example():
    w = fit_normal_equations(add_intercept(np.array([0.0, 1, 2])), np.array([1.0, 3, 4]))
    assert w == pytest.approx([7 / 6, 3 / 2])


def test_gradient_matches_finite_differences():
    A = add_intercept(X_DIA)
    rng = np.random.default_rng(1)
    for _ in range(3):
        w = rng.normal(size=A.shape[1]) * 100
        h = 1e-5
        num = np.array([(mse_loss(A, Y_DIA, w + h * e) - mse_loss(A, Y_DIA, w - h * e)) / (2 * h)
                        for e in np.eye(len(w))])
        assert mse_gradient(A, Y_DIA, w) == pytest.approx(num, rel=1e-6, abs=1e-6)


@pytest.mark.parametrize("method", ["normal", "qr", "lstsq", "gd"])
def test_matches_sklearn_on_diabetes(method):
    sk = LinearRegression().fit(X_DIA, Y_DIA)
    ours = LinearRegressionScratch(method, n_iter=20_000).fit(X_DIA, Y_DIA)
    assert ours.coef_ == pytest.approx(sk.coef_, abs=1e-6)
    assert ours.intercept_ == pytest.approx(sk.intercept_, abs=1e-6)
    assert ours.predict(X_DIA[:20]) == pytest.approx(sk.predict(X_DIA[:20]), abs=1e-6)


def test_residuals_orthogonal_to_columns():
    A = add_intercept(X_DIA)
    r = Y_DIA - A @ fit_qr(A, Y_DIA)
    assert np.abs(A.T @ r).max() < 1e-8


def test_back_substitution_against_numpy():
    rng = np.random.default_rng(2)
    R = np.triu(rng.normal(size=(6, 6))) + 5 * np.eye(6)
    b = rng.normal(size=6)
    assert back_substitution(R, b) == pytest.approx(np.linalg.solve(R, b))
    with pytest.raises(np.linalg.LinAlgError):
        back_substitution(np.zeros((2, 2)), np.ones(2))


def test_qr_beats_normal_equations_when_ill_conditioned():
    x = np.linspace(0, 1, 50)
    V = np.vander(x, 11, increasing=True)
    w_true = np.ones(11)
    y = V @ w_true
    err = {f.__name__: np.linalg.norm(f(V, y) - w_true) for f in (fit_normal_equations, fit_qr, fit_lstsq)}
    assert err["fit_qr"] < 1e-7 and err["fit_lstsq"] < 1e-7
    assert err["fit_normal_equations"] > 100 * err["fit_qr"]


def test_gradient_descent_loss_decreases_and_converges():
    X, y = house_data()
    A = add_intercept((X - X.mean(0)) / X.std(0))
    w, hist = fit_gradient_descent(A, y, 0.9 * max_stable_learning_rate(A), n_iter=500)
    assert all(b <= a + 1e-9 for a, b in zip(hist, hist[1:]))   # any lr < 2/L decreases a quadratic
    assert w == pytest.approx(fit_qr(A, y), rel=1e-8)


def test_gradient_descent_diverges_above_limit():
    X, y = house_data()
    A = add_intercept((X - X.mean(0)) / X.std(0))
    _, hist = fit_gradient_descent(A, y, 1.05 * max_stable_learning_rate(A), n_iter=300)
    assert hist[-1] > hist[0]


def test_r2_matches_sklearn():
    rng = np.random.default_rng(3)
    y, yhat = rng.normal(size=40), rng.normal(size=40)
    assert r2_score_scratch(y, yhat) == pytest.approx(r2_score(y, yhat))


def test_bad_method():
    with pytest.raises(ValueError):
        LinearRegressionScratch("magic")


def test_ex1_residual_sum_zero():
    assert abs(residual_sum(add_intercept(X_DIA), Y_DIA)) < 1e-8
    # Without the ones column the residuals need not sum to zero.
    assert abs(residual_sum(X_DIA, Y_DIA)) > 1


def test_ex2_simple_regression():
    rng = np.random.default_rng(4)
    x = rng.normal(size=30)
    y = 3 - 2 * x + rng.normal(size=30)
    assert simple_regression(x, y) == pytest.approx(tuple(fit_qr(add_intercept(x), y)))


def test_ex3_minibatch_sgd():
    X, y = house_data()
    A = add_intercept((X - X.mean(0)) / X.std(0))
    best = mse_loss(A, y, fit_qr(A, y))
    w = fit_minibatch_sgd(A, y, lr=0.1, epochs=60, batch_size=16, seed=0)
    assert mse_loss(A, y, w) < 1.01 * best


def test_ex4_min_norm_with_duplicate_column():
    X2 = np.column_stack([X_DIA, X_DIA[:, 2]])
    A1, A2 = add_intercept(X_DIA), add_intercept(X2)
    w1, w2 = fit_qr(A1, Y_DIA), min_norm_solution(A2, Y_DIA)
    assert A2 @ w2 == pytest.approx(A1 @ w1, abs=1e-6)
    assert w2[3] == pytest.approx(w2[-1]) and w2[3] + w2[-1] == pytest.approx(w1[3])


def test_ex5_householder_qr():
    rng = np.random.default_rng(5)
    A = rng.normal(size=(9, 4))
    Q, R = householder_qr(A)
    assert Q.shape == (9, 4) and R.shape == (4, 4)
    assert Q @ R == pytest.approx(A, abs=1e-12)
    assert Q.T @ Q == pytest.approx(np.eye(4), abs=1e-12)
    assert np.allclose(np.tril(R, -1), 0)
    x = np.linspace(0, 1, 50)
    V = np.vander(x, 11, increasing=True)
    Qv, Rv = householder_qr(V)
    w = back_substitution(Rv, Qv.T @ (V @ np.ones(11)))
    assert np.linalg.norm(w - 1) / np.linalg.norm(np.ones(11)) < 1e-7
