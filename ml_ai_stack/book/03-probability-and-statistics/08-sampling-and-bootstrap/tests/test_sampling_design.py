import numpy as np
import pandas as pd

from sampling_design import (proportional_allocation, simple_random_sample, stratified_mean,
                             stratified_sample, stratified_variance, stratum_shares)


def make_population(seed=0):
    rng = np.random.default_rng(seed)
    sizes = {"light": 9000, "heavy": 1000}
    means = {"light": 10.0, "heavy": 60.0}
    rows = [pd.DataFrame({"stratum": h, "y": rng.normal(means[h], 8.0, n)}) for h, n in sizes.items()]
    return pd.concat(rows).reset_index(drop=True)


POP = make_population()
W = stratum_shares(POP, "stratum")
TRUTH = POP["y"].mean()


def test_shares_sum_to_one():
    assert abs(sum(W.values()) - 1) < 1e-12 and W["light"] == 0.9


def test_stratified_sample_sizes_and_weights():
    s = stratified_sample(POP, "stratum", {"light": 90, "heavy": 10}, seed=1)
    assert s["stratum"].value_counts().to_dict() == {"light": 90, "heavy": 10}
    assert abs(s["design_weight"].sum() - len(POP)) < 1e-9
    assert stratified_sample(POP, "stratum", 7)["stratum"].value_counts().tolist() == [7, 7]
    assert proportional_allocation(W, 100) == {"heavy": 10, "light": 90}


def _repeat(fn, reps=500):
    return np.array([fn(i) for i in range(reps)])


def test_stratified_estimator_is_unbiased():
    est = _repeat(lambda i: stratified_mean(stratified_sample(POP, "stratum", {"light": 45, "heavy": 5}, seed=i), W))
    se = est.std(ddof=1) / np.sqrt(len(est))
    assert abs(est.mean() - TRUTH) < 2 * se


def test_stratified_beats_simple_random_when_strata_differ():
    strat = _repeat(lambda i: stratified_mean(stratified_sample(POP, "stratum", {"light": 45, "heavy": 5}, seed=i), W), 400)
    srs = _repeat(lambda i: simple_random_sample(POP, 50, seed=i)["y"].mean(), 400)
    assert strat.std() < srs.std()


def test_unweighted_mean_of_oversample_is_biased_weighted_is_not():
    over = {"light": 50, "heavy": 50}
    plain = _repeat(lambda i: stratified_sample(POP, "stratum", over, seed=i)["y"].mean(), 300)
    weighted = _repeat(lambda i: stratified_mean(stratified_sample(POP, "stratum", over, seed=i), W), 300)
    assert abs(plain.mean() - TRUTH) > 10
    assert abs(weighted.mean() - TRUTH) < 2 * weighted.std() / np.sqrt(300)


def test_variance_formula_matches_simulation():
    n_per = {"light": 45, "heavy": 5}
    est = _repeat(lambda i: stratified_mean(stratified_sample(POP, "stratum", n_per, seed=i), W), 600)
    formula = np.mean([stratified_variance(stratified_sample(POP, "stratum", n_per, seed=i), W) for i in range(60)])
    assert abs(formula / est.var() - 1) < 0.3
