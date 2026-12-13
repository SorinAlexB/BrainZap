import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from covariate_reweight import density_ratio_weights, effective_sample_size, group_weights, weighted_mse


def test_group_weights_values_and_mass():
    w = group_weights({"a": 0.3, "b": 0.7}, {"a": 0.6, "b": 0.4})
    assert w["a"] == pytest.approx(2.0) and w["b"] == pytest.approx(0.4 / 0.7)
    assert 0.3 * w["a"] + 0.7 * w["b"] == pytest.approx(1.0)          # weights keep total mass
    with pytest.raises(ValueError):
        group_weights({"a": 0.5, "b": 0.5}, {"a": 0.6, "c": 0.4})
    with pytest.raises(ValueError):
        group_weights({"a": 0.5, "b": 0.4}, {"a": 0.6, "b": 0.4})


def spend(n, share, rng):
    g = (rng.random(n) < share).astype(int)
    x = rng.normal(size=n)
    return x[:, None], np.where(g == 1, 3 + 0.5 * x, 1 + 2.0 * x) + rng.normal(0, 0.5, n), g


def test_group_reweighting_lowers_error_under_the_designed_shift():
    rng = np.random.default_rng(0)
    X, y, g = spend(4000, 0.3, rng)
    Xn, yn, _ = spend(8000, 0.6, rng)
    w = np.where(g == 1, 2.0, 0.4 / 0.7)
    plain = weighted_mse(yn, LinearRegression().fit(X, y).predict(Xn))
    fixed = weighted_mse(yn, LinearRegression().fit(X, y, sample_weight=w).predict(Xn))
    oracle = weighted_mse(yn, LinearRegression().fit(Xn, yn).predict(Xn))
    assert fixed < plain - 0.4 and fixed == pytest.approx(oracle, rel=0.05)
    assert w.sum() / len(w) == pytest.approx(1.0, abs=0.05)


def test_density_ratio_close_to_truth_for_gaussians():
    rng = np.random.default_rng(1)
    Xr, Xn = rng.normal(0, 1, (4000, 1)), rng.normal(1, 1, (4000, 1))
    w = density_ratio_weights(Xr, Xn)
    assert np.corrcoef(w, np.exp(Xr[:, 0] - 0.5))[0, 1] > 0.99
    assert w.mean() == pytest.approx(1.0, abs=0.1)
    assert effective_sample_size(w) < len(w)


def test_effective_sample_size_properties():
    assert effective_sample_size(np.ones(50)) == pytest.approx(50)
    assert effective_sample_size(np.array([1.0, 0, 0, 0])) == pytest.approx(1.0)


def test_no_input_shift_gives_unit_weights_and_no_repair():
    rng = np.random.default_rng(2)
    Xa = rng.normal(size=(3000, 1))
    Xb = rng.normal(size=(3000, 1))
    w = density_ratio_weights(Xa, Xb)
    assert abs(w.mean() - 1) < 0.05 and w.std() < 0.2
    ya, yb = 2 * Xa[:, 0], -2 * Xb[:, 0]
    m = LinearRegression().fit(Xa, ya, sample_weight=w)
    assert weighted_mse(yb, m.predict(Xb)) > 10


def test_dropping_an_artefact_feature_keeps_accuracy():
    rng = np.random.default_rng(3)

    def world(n, art):
        y = (rng.random(n) < 0.5).astype(int)
        return np.c_[y + rng.normal(0, 1.2, n), (1.5 * y if art else 0) + rng.normal(0, 0.5, n)], y
    Xa, ya = world(4000, True)
    Xb, yb = world(4000, False)
    both, one = LogisticRegression().fit(Xa, ya), LogisticRegression().fit(Xa[:, :1], ya)
    assert both.score(Xb, yb) < 0.6 and one.score(Xb[:, :1], yb) > 0.62
