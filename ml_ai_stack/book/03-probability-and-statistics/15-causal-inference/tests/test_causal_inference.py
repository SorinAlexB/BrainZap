import networkx as nx
import numpy as np
import pytest
import statsmodels.formula.api as smf
import pandas as pd
from sklearn.linear_model import LogisticRegression

from causal_inference import (all_valid_backdoor_sets, backdoor_adjusted_rate, backdoor_paths, diff_in_diff,
                              fit_propensity, ipw_ate, is_valid_backdoor_set, naive_difference,
                              regression_adjusted_ate, stratified_ate)
from causal_inference_solutions import aipw_ate, is_simpson_reversal, placebo_did, standardization_ate

KS = {("A", "small"): 81, ("A", "large"): 192, ("B", "small"): 234, ("B", "large"): 55}
KT = {("A", "small"): 87, ("A", "large"): 263, ("B", "small"): 270, ("B", "large"): 80}


def confounded(n, seed, effect=1.0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    t = rng.random(n) < 1 / (1 + np.exp(-1.5 * x))
    y = effect * t - 2.0 * x + rng.normal(size=n)
    return x, t, y


def test_kidney_stone_adjustment_by_hand():
    pz_small = (87 + 270) / 700
    a = 81 / 87 * pz_small + 192 / 263 * (1 - pz_small)
    b = 234 / 270 * pz_small + 55 / 80 * (1 - pz_small)
    assert backdoor_adjusted_rate(KS, KT, "A") == pytest.approx(a)
    assert backdoor_adjusted_rate(KS, KT, "B") == pytest.approx(b)
    assert a > b and 273 / 350 < 289 / 350
    assert is_simpson_reversal(KS, KT, "A", "B")
    assert not is_simpson_reversal({(t, z): 1 for t in "AB" for z in "xy"}, {(t, z): 2 for t in "AB" for z in "xy"}, "A", "B")


def test_estimators_recover_true_effect():
    x, t, y = confounded(40_000, 0)
    assert naive_difference(t, y) < 0
    assert regression_adjusted_ate(t, y, x) == pytest.approx(1.0, abs=0.06)
    e = fit_propensity(x, t)
    assert ipw_ate(t, y, e) == pytest.approx(1.0, abs=0.1)
    assert ipw_ate(t, y, e, normalized=False) == pytest.approx(1.0, abs=0.15)


def test_propensity_matches_sklearn():
    x, t, _ = confounded(3000, 1)
    ref = LogisticRegression(C=np.inf, tol=1e-12, max_iter=10_000).fit(x[:, None], t).predict_proba(x[:, None])[:, 1]
    assert np.allclose(fit_propensity(x, t), ref, atol=1e-6)


def test_ipw_with_true_propensity_and_randomized_case():
    rng = np.random.default_rng(2)
    n = 50_000
    t = rng.random(n) < 0.3
    y = 2.0 * t + rng.normal(size=n)
    e = np.full(n, 0.3)
    assert ipw_ate(t, y, e) == pytest.approx(naive_difference(t, y))   # constant propensity: IPW = difference
    assert naive_difference(t, y) == pytest.approx(2.0, abs=0.05)


def test_stratified_ate_and_positivity():
    rng = np.random.default_rng(3)
    z = rng.integers(0, 3, 30_000)
    t = rng.random(30_000) < np.array([0.2, 0.5, 0.8])[z]
    y = 1.5 * t + 3.0 * z + rng.normal(size=30_000)
    assert stratified_ate(t, y, z) == pytest.approx(1.5, abs=0.05)
    assert naive_difference(t, y) > 2.5
    with pytest.raises(ValueError):
        stratified_ate([1, 1, 0], [1.0, 2.0, 3.0], [0, 0, 1])


def test_backdoor_criterion_on_examples():
    G = nx.DiGraph([("income", "premium"), ("income", "spend"), ("premium", "engagement"),
                    ("engagement", "spend"), ("premium", "survey"), ("spend", "survey")])
    assert backdoor_paths(G, "premium", "spend") == [["premium", "income", "spend"]]
    assert all_valid_backdoor_sets(G, "premium", "spend") == [{"income"}]
    kidney = nx.DiGraph([("Z", "T"), ("Z", "Y"), ("T", "Y")])
    assert not is_valid_backdoor_set(kidney, "T", "Y", set())
    assert is_valid_backdoor_set(kidney, "T", "Y", {"Z"})


def test_m_bias_graph():
    M = nx.DiGraph([("A", "T"), ("A", "M"), ("B", "M"), ("B", "Y"), ("T", "Y")])
    valid = all_valid_backdoor_sets(M, "T", "Y")
    assert set() in valid and {"M"} not in valid
    assert {"A", "M"} in valid and {"B", "M"} in valid and {"A", "B", "M"} in valid
    assert len(valid) == 7


def test_diff_in_diff_matches_regression_interaction():
    rng = np.random.default_rng(4)
    n = 400
    tp, ta = 25 + rng.normal(0, 2, n), 30 + rng.normal(0, 2, n)
    cp, ca = 20 + rng.normal(0, 2, n), 23 + rng.normal(0, 2, n)
    df = pd.DataFrame({"y": np.concatenate([tp, ta, cp, ca]), "treated": np.repeat([1, 1, 0, 0], n),
                       "after": np.repeat([0, 1, 0, 1], n)})
    coef = smf.ols("y ~ treated * after", data=df).fit().params["treated:after"]
    assert diff_in_diff(tp, ta, cp, ca) == pytest.approx(coef)
    assert coef == pytest.approx(2.0, abs=0.5)


def test_standardization_handles_effect_heterogeneity():
    rng = np.random.default_rng(5)
    n = 60_000
    x = rng.normal(0.5, 1, n)
    t = rng.random(n) < 1 / (1 + np.exp(-1.5 * (x - 1.5)))   # mostly high-x units are treated
    y = (1 + x) * t - 2 * x + rng.normal(size=n)         # ATE = 1 + E[X] = 1.5
    assert standardization_ate(t, y, x) == pytest.approx(1.5, abs=0.05)
    assert abs(regression_adjusted_ate(t, y, x) - 1.5) > 0.1   # one shared slope is misspecified here


def test_placebo_did_detects_diverging_trends():
    rng = np.random.default_rng(6)
    n = 500
    noise = lambda: rng.normal(0, 1, n)
    assert abs(placebo_did(10 + noise(), 11 + noise(), 5 + noise(), 6 + noise())) < 0.3
    assert placebo_did(10 + noise(), 12 + noise(), 5 + noise(), 6 + noise()) == pytest.approx(1.0, abs=0.3)


def test_aipw_is_doubly_robust():
    rng = np.random.default_rng(7)
    n = 40_000
    x = rng.normal(size=n)
    t = rng.random(n) < 1 / (1 + np.exp(-x))
    y = 1.0 * t + x + x ** 2 + rng.normal(size=n)       # outcome model in x alone is misspecified
    assert aipw_ate(t, y, x) == pytest.approx(1.0, abs=0.1)              # propensity correct
    assert aipw_ate(t, y, x, np.column_stack([x, x ** 2])) == pytest.approx(1.0, abs=0.05)


def test_constructed_reversal_from_exercise_1():
    s = {("A", "easy"): 18, ("A", "hard"): 90, ("B", "easy"): 160, ("B", "hard"): 8}
    n = {("A", "easy"): 20, ("A", "hard"): 180, ("B", "easy"): 200, ("B", "hard"): 20}
    assert is_simpson_reversal(s, n, "A", "B")
    assert backdoor_adjusted_rate(s, n, "A") > backdoor_adjusted_rate(s, n, "B")
