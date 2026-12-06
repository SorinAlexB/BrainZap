import numpy as np
import pytest
import torch

import interpret_networks as inet
from interpret_solutions import ig_numeric

torch.set_num_threads(1)


@pytest.fixture(scope="module")
def digits_model():
    Xtr, ytr, Xte, yte = inet.load_digit_arrays()
    return inet.train_digit_mlp(Xtr, ytr), Xtr, ytr, Xte, yte


def test_model_is_accurate(digits_model):
    net, _, _, Xte, yte = digits_model
    with torch.no_grad():
        assert (net(torch.tensor(Xte)).argmax(1).numpy() == yte).mean() > 0.95


def test_completeness_error_below_1e_2_at_200_steps(digits_model):
    net, _, _, Xte, yte = digits_model
    for i in range(5):
        assert inet.completeness_gap(net, Xte[i], np.zeros(64, np.float32), int(yte[i]), 200) < 1e-2


def test_completeness_gap_shrinks_with_steps(digits_model):
    net, _, _, Xte, yte = digits_model
    gaps = [inet.completeness_gap(net, Xte[0], np.zeros(64, np.float32), int(yte[0]), s) for s in (1, 10, 100)]
    assert gaps[0] > gaps[1] > gaps[2]


def test_ig_zero_attribution_where_input_equals_baseline(digits_model):
    net, _, _, Xte, yte = digits_model
    b = Xte[0].copy()
    assert np.allclose(inet.integrated_gradients(net, Xte[0], b, int(yte[0]), 10), 0.0)


def test_ig_numeric_matches_hand_calculation():
    f_grad = lambda x: np.array([x[1], x[0], 2 * x[2]])
    a = ig_numeric(f_grad, [2.0, 3.0, 4.0], [0, 0, 0], steps=2000)
    assert a.sum() == pytest.approx(2 * 3 + 16, abs=1e-3)
    assert a[2] == pytest.approx(16.0, abs=1e-3) and a[0] == pytest.approx(3.0, abs=1e-3)


def test_blur_keeps_shape_and_averages():
    img = np.zeros(64); img[27] = 9.0
    out = inet.blur_image(img)
    assert out.shape == (64,) and out[27] == pytest.approx(1.0) and out.sum() > 0


def _loan_setup():
    X, y, _ = inet.make_loans()
    sd = X.std(axis=0)
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(C=100, max_iter=2000).fit(X / sd, y)
    return X, sd, clf, clf.coef_[0] / sd, float(clf.intercept_[0])


def test_counterfactual_flips_and_respects_constraints():
    X, sd, clf, w, b = _loan_setup()
    x = X[X @ w + b < -1][0]
    lo, hi = np.array([15, 0.2, 0, 21]), np.array([x[0] + 10, 0.9, x[2] + 2, 70])
    cf = inet.counterfactual_l1(w, b, x, sd, lo, hi, np.array([1, 1, 1, 0], bool))
    assert cf is not None and clf.predict((cf / sd)[None])[0] == 1
    assert cf[3] == x[3] and (cf >= lo - 1e-9).all() and (cf <= hi + 1e-9).all()


def test_counterfactual_none_when_limits_too_tight():
    X, sd, clf, w, b = _loan_setup()
    x = X[X @ w + b < -1][0]
    lo, hi = np.array([15, 0.39, 0, 21]), np.array([x[0] + 1, 0.9, x[2], 70])
    assert inet.counterfactual_l1(w, b, x, sd, lo, hi, np.array([1, 1, 1, 0], bool)) is None


def test_counterfactual_hand_example():
    w, b = np.array([2.0, -1.0]), 0.0
    cf = inet.counterfactual_l1(w, b, np.array([0.0, 1.0]), np.ones(2), np.array([-5.0, 0.5]), np.array([5.0, 5.0]),
                                np.array([True, True]))
    # moving feature 0 gains 2 per unit and feature 1 only 1 per unit, so feature 0 rises to just over 0.5
    assert cf[0] == pytest.approx(0.5, abs=0.02) and cf[1] == 1.0


def test_nearest_examples_orders_by_distance():
    H = np.array([[0.0, 0.0], [1.0, 1.0], [0.1, 0.0], [5.0, 5.0]])
    assert inet.nearest_examples(H, np.array([0.0, 0.0]), 3).tolist() == [0, 2, 1]
