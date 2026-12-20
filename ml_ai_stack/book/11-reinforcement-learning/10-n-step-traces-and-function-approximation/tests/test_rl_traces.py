import numpy as np
import pytest

from rl_traces import (MountainCar, TileCoder, baird, baird_features, big_walk_true_values, gradient_mc_aggregation,
                       lambda_returns, n_step_td, offline_lambda_return_update, offline_td_lambda_update,
                       random_walk_episode, sarsa_lambda_mountain_car, semi_gradient_td_aggregation,
                       state_distribution, td_lambda, true_values_walk, ve)


def test_walk_and_true_values():
    states, rewards = random_walk_episode(np.random.default_rng(0))
    assert states[0] == 10 and rewards[-1] in (-1.0, 1.0) and all(r == 0 for r in rewards[:-1])
    v = true_values_walk()
    assert v[10] == pytest.approx(0.0) and v[19] == pytest.approx(0.9)


def test_n_step_extremes_and_learning():
    err1 = np.mean([n_step_td(4, 0.4, seed=s)[0] for s in range(20)])
    err0 = np.sqrt(np.mean(true_values_walk()[1:-1] ** 2))
    assert err1 < err0


def test_lambda_return_limits():
    states, rewards = random_walk_episode(np.random.default_rng(3))
    V = np.r_[0, np.linspace(-0.5, 0.5, 19), 0]
    G1 = lambda_returns(states, rewards, V, lam=1.0)
    assert np.allclose(G1, sum(rewards))
    G0 = lambda_returns(states, rewards, V, lam=0.0)
    assert G0[0] == pytest.approx(rewards[0] + V[states[1]])


def test_forward_equals_backward_offline():
    for seed in range(3):
        states, rewards = random_walk_episode(np.random.default_rng(seed))
        V = np.r_[0, np.random.default_rng(9).normal(0, 0.2, 19), 0]
        a = offline_lambda_return_update(states, rewards, V, 0.7, 0.1)
        b = offline_td_lambda_update(states, rewards, V, 0.7, 0.1)
        assert np.allclose(a, b, atol=1e-12)


def test_replacing_traces_stable_where_accumulating_diverge():
    with np.errstate(all="ignore"):
        acc = td_lambda(0.95, 0.6, seed=0)[0]
    rep = td_lambda(0.95, 0.6, seed=0, trace="replacing")[0]
    assert (not np.isfinite(acc) or acc > 1) and rep < 0.6


def test_aggregation_mc_beats_td_asymptotically():
    true = big_walk_true_values()
    assert true[500] == pytest.approx(0.0, abs=0.01) and true[1000] > 0.9
    mu = state_distribution(500)
    assert ve(gradient_mc_aggregation(1500, 5e-4), true, mu) < ve(semi_gradient_td_aggregation(1500, 5e-3), true, mu)


def test_tile_coder_and_mountain_car():
    tc = TileCoder()
    for x, v in [(-1.2, -0.07), (0.5, 0.07), (-0.5, 0.0)]:
        idx = tc.active(x, v, 2)
        assert len(set(idx)) == 8 and idx.max() < tc.size
    lengths = sarsa_lambda_mountain_car(20, seed=0)
    assert lengths[-1] < lengths[0] / 3


def test_baird_divergence_and_tdc():
    assert baird_features().shape == (7, 8)
    assert baird("semi_gradient_td", steps=1500)[-1] > 100
    assert baird("tdc", steps=5000)[-1] < 1
