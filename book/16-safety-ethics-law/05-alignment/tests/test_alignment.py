import math

import numpy as np
import pytest
from scipy.special import expit, kl_div  # noqa: F401
from sklearn.linear_model import LogisticRegression

from alignment_toy import (best_of_n_true_reward, boat_race_best_return,
                           bt_loss, bradley_terry_prob, fit_reward_model,
                           gaussian_error, heavy_tail_error, kl_divergence,
                           kl_regularised_policy, make_preferences,
                           preference_accuracy, sigmoid,
                           zero_failure_upper_bound)
from alignment_solutions import (beta_for_kl_budget, shift_invariance_gap,
                                 failure_free_tests_needed)


def test_sigmoid_matches_scipy_and_is_stable():
    z = np.array([-1000.0, -5.0, 0.0, 5.0, 1000.0])
    assert np.allclose(sigmoid(z), expit(z))


def test_bradley_terry_is_symmetric_and_shift_invariant():
    assert bradley_terry_prob(1.0, 1.0) == pytest.approx(0.5)
    assert bradley_terry_prob(2.0, -1.0) + bradley_terry_prob(-1.0, 2.0) == pytest.approx(1.0)
    assert shift_invariance_gap(1.3, -0.4, 100.0) < 1e-12


def test_bt_gradient_matches_finite_differences():
    rng = np.random.default_rng(0)
    winners, losers = make_preferences(rng, np.array([1.0, -2.0, 0.5]), 50)
    w = rng.normal(size=3)
    diff = winners - losers
    analytic = -(diff * sigmoid(-(diff @ w))[:, None]).mean(axis=0)
    eps = 1e-6
    numeric = np.array([
        (bt_loss(w + eps * e, winners, losers) - bt_loss(w - eps * e, winners, losers)) / (2 * eps)
        for e in np.eye(3)
    ])
    assert np.allclose(analytic, numeric, atol=1e-6)


def test_fit_matches_sklearn_logistic_regression():
    rng = np.random.default_rng(1)
    winners, losers = make_preferences(rng, np.array([2.0, -1.0, 0.5, 0.0, 0.0]), 2000)
    w = fit_reward_model(winners, losers, steps=500)
    diff = winners - losers
    clf = LogisticRegression(C=1e6, fit_intercept=False, max_iter=2000).fit(
        np.vstack([diff, -diff]), np.r_[np.ones(len(diff)), np.zeros(len(diff))])
    assert np.allclose(w, clf.coef_[0], atol=0.02)
    assert preference_accuracy(w, winners, losers) > 0.8


def test_loss_decreases_with_training():
    rng = np.random.default_rng(2)
    winners, losers = make_preferences(rng, np.array([1.0, 1.0]), 500)
    assert bt_loss(fit_reward_model(winners, losers, steps=200), winners, losers) < math.log(2)


def test_best_of_n_gaussian_increases_heavy_tail_collapses():
    ns = [1, 8, 4096]
    g = [best_of_n_true_reward(np.random.default_rng(0), n, 2000, gaussian_error) for n in ns]
    h = [best_of_n_true_reward(np.random.default_rng(0), n, 2000, heavy_tail_error) for n in ns]
    assert g[0] < g[1] < g[2]
    assert h[1] > h[0] + 0.3          # a little optimisation helps
    assert h[2] < h[1] - 0.3          # a lot hurts


def test_kl_policy_is_a_distribution_and_is_optimal():
    pi_ref = np.array([0.5, 0.3, 0.15, 0.05])
    r = np.array([0.0, 1.0, 2.0, 3.0])
    beta = 0.7
    pi = kl_regularised_policy(pi_ref, r, beta)
    assert pi.sum() == pytest.approx(1.0)

    def objective(p):
        return p @ r - beta * kl_divergence(p, pi_ref)

    rng = np.random.default_rng(0)
    for _ in range(200):
        q = rng.dirichlet(np.ones(4))
        assert objective(q) <= objective(pi) + 1e-12


def test_kl_policy_limits():
    pi_ref = np.array([0.25, 0.25, 0.5])
    r = np.array([0.0, 1.0, 0.5])
    assert np.allclose(kl_regularised_policy(pi_ref, r, 1e6), pi_ref, atol=1e-5)
    assert kl_regularised_policy(pi_ref, r, 1e-3).argmax() == 1


def test_boat_race():
    gamed = boat_race_best_return(30, 5, 1, 1.0, 1.5)
    fixed = boat_race_best_return(30, 5, 1, 1.0, 1.5, target_respawns=False)
    best_finishing = boat_race_best_return(30, 5, 1, 1.0, 1.5, must_finish=True)
    assert gamed == (15.0, False)
    assert fixed == (2.5, True)
    # gaming is strictly better than every finishing strategy, so no optimal strategy finishes
    assert best_finishing == (14.5, True)
    assert best_finishing[0] < gamed[0]
    # with a bonus of exactly 2 the best finishing strategy ties with bouncing
    assert boat_race_best_return(30, 5, 1, 1.0, 2.0, must_finish=True)[0] == 15.0
    # a big enough finishing bonus makes finishing optimal even when gameable
    assert boat_race_best_return(30, 5, 1, 1.0, 20.0)[1] is True


def test_zero_failure_bound():
    assert zero_failure_upper_bound(100) == pytest.approx(0.0295, abs=1e-4)
    assert zero_failure_upper_bound(100) < 3 / 100
    with pytest.raises(ValueError):
        zero_failure_upper_bound(0)
    assert zero_failure_upper_bound(10) > zero_failure_upper_bound(1000)


def test_solutions():
    n = failure_free_tests_needed(0.01)
    assert zero_failure_upper_bound(n) <= 0.01 < zero_failure_upper_bound(n - 1)
    pi_ref = np.array([0.5, 0.3, 0.15, 0.05])
    r = np.array([0.0, 1.0, 2.0, 3.0])
    beta = beta_for_kl_budget(pi_ref, r, 0.5)
    assert kl_divergence(kl_regularised_policy(pi_ref, r, beta), pi_ref) == pytest.approx(0.5, abs=1e-6)


def test_ties_pull_rewards_together():
    from alignment_solutions import reward_model_with_ties
    rng = np.random.default_rng(3)
    a = rng.normal(size=(200, 2))
    b = a + np.array([1.0, 0.0])          # tied pairs differ only along feature 0
    empty = np.zeros((0, 2))
    w = reward_model_with_ties(empty, empty, a, b)
    assert abs(w[0]) < 1e-6               # symmetric ties: no preference learned


def test_heavy_tail_df5_peaks_later():
    f = lambda r, s: heavy_tail_error(r, s, 5)
    v = {n: best_of_n_true_reward(np.random.default_rng(1), n, 2000, f) for n in (8, 64, 4096)}
    assert v[64] > v[8] > v[4096]
