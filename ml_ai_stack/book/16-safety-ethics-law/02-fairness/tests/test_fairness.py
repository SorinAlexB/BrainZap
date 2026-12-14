import numpy as np
import pytest
from sklearn.calibration import calibration_curve
from sklearn.metrics import confusion_matrix, precision_score, recall_score

from fairness import (apply_thresholds, calibration_by_group, chouldechova_fpr, confusion,
                      demographic_parity_difference, disparate_impact_ratio,
                      equal_opportunity_thresholds, equalized_odds_difference, group_rates,
                      make_lending_data, reweighing_weights, threshold_for_rate)
from fairness_solutions import (bootstrap_gap_ci, class_balance, equal_opportunity_difference,
                                implied_fpr_gap, perfect_predictor_report)


@pytest.fixture(scope="module")
def world():
    D = make_lending_data(n=6000, seed=1)
    rng = np.random.default_rng(1)
    yhat = (rng.random(6000) < np.where(D["a"] == 0, 0.6, 0.4)).astype(int)
    return D["y"], yhat, D["a"]


def test_confusion_matches_sklearn(world):
    y, yhat, _ = world
    tn, fp, fn, tp = confusion_matrix(y, yhat).ravel()
    assert confusion(y, yhat) == {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def test_rates_match_sklearn(world):
    y, yhat, a = world
    for g, r in group_rates(y, yhat, a).items():
        m = a == g
        assert r["tpr"] == pytest.approx(recall_score(y[m], yhat[m]))
        assert r["ppv"] == pytest.approx(precision_score(y[m], yhat[m]))
        assert r["selection_rate"] == pytest.approx(yhat[m].mean())
        assert r["base_rate"] == pytest.approx(y[m].mean())


def test_rates_undefined_is_nan():
    r = group_rates(np.array([0, 0]), np.array([0, 0]), np.array([1, 1]))[1]
    assert np.isnan(r["tpr"]) and np.isnan(r["ppv"])


def test_demographic_parity_hand_computed():
    yhat = np.array([1, 1, 0, 0, 1, 0, 0, 0])
    a = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    assert demographic_parity_difference(yhat, a) == pytest.approx(0.25)
    assert disparate_impact_ratio(yhat, a) == pytest.approx(0.5)


def test_equalized_odds_hand_computed():
    y = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    yhat = np.array([1, 1, 1, 0, 1, 0, 0, 0])
    a = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    # group 0: TPR 1, FPR 0.5; group 1: TPR 0.5, FPR 0
    assert equalized_odds_difference(y, yhat, a) == pytest.approx(0.5)
    assert equal_opportunity_difference(y, yhat, a) == pytest.approx(0.5)


def test_chouldechova_identity_is_exact(world):
    y, yhat, a = world
    for r in group_rates(y, yhat, a).values():
        assert chouldechova_fpr(r["base_rate"], r["ppv"], r["tpr"]) == pytest.approx(r["fpr"])


def test_chouldechova_worked_example():
    assert chouldechova_fpr(0.6, 0.75, 0.75) == pytest.approx(0.375)
    assert chouldechova_fpr(0.4, 0.75, 0.75) == pytest.approx(1 / 6)


def test_calibration_matches_sklearn():
    D = make_lending_data(n=5000, seed=2)
    rng = np.random.default_rng(0)
    s = rng.random(5000)
    for g, rows in calibration_by_group(D["y"], s, D["a"], bins=5).items():
        m = D["a"] == g
        frac, mean = calibration_curve(D["y"][m], s[m], n_bins=5, strategy="uniform")
        assert np.allclose(frac, [r[1] for r in rows]) and np.allclose(mean, [r[0] for r in rows])


def test_threshold_for_rate():
    v = np.arange(10, dtype=float)
    t = threshold_for_rate(v, 0.3)
    assert np.mean(v >= t) == pytest.approx(0.3)


def test_group_thresholds_equalize_tpr_on_fit_data():
    D = make_lending_data(n=8000, seed=3)
    rng = np.random.default_rng(3)
    s = np.clip(0.5 + 0.2 * (D["y"] - 0.5) + 0.2 * rng.normal(size=8000) - 0.05 * D["a"], 0, 1)
    th = equal_opportunity_thresholds(D["y"], s, D["a"], 0.7)
    yhat = apply_thresholds(s, D["a"], th)
    r = group_rates(D["y"], yhat, D["a"])
    assert r[0]["tpr"] == pytest.approx(0.7, abs=0.01) and r[1]["tpr"] == pytest.approx(0.7, abs=0.01)


def test_reweighing_makes_label_independent_of_group():
    D = make_lending_data(n=5000, seed=4)
    w = reweighing_weights(D["y"], D["a"])
    rate = [np.average(D["y"][D["a"] == g], weights=w[D["a"] == g]) for g in (0, 1)]
    assert rate[0] == pytest.approx(rate[1])
    assert w.sum() == pytest.approx(len(w))


def test_impossibility_perfect_predictor_is_the_exception(world):
    y, _, a = world
    rep = perfect_predictor_report(y, a)
    assert rep["tpr_gap"] == 0 and rep["fpr_gap"] == 0 and rep["ppv_gap"] == 0


def test_implied_fpr_gap():
    assert implied_fpr_gap() == pytest.approx(0.1125)


def test_bootstrap_interval_contains_point_estimate(world):
    _, yhat, a = world
    lo, hi = bootstrap_gap_ci(yhat, a, n_boot=200)
    point = demographic_parity_difference(yhat, a)
    assert lo <= point <= hi and hi - lo < 0.1


def test_calibrated_scores_violate_class_balance():
    """Kleinberg et al.: calibrated within groups plus unequal base rates breaks balance."""
    rng = np.random.default_rng(0)
    n = 40000
    a = (rng.random(n) < 0.5).astype(int)
    s = np.where(a == 0, rng.beta(4, 2, n), rng.beta(2, 4, n))   # group 0 scores higher
    y = (rng.random(n) < s).astype(int)                          # calibrated by construction
    cal = calibration_by_group(y, s, a, bins=5)
    for rows in cal.values():
        assert all(abs(m - f) < 0.05 for m, f, c in rows if c > 300)
    bal = class_balance(y, s, a)
    assert bal[0][0] - bal[1][0] > 0.05 and bal[0][1] - bal[1][1] > 0.05
