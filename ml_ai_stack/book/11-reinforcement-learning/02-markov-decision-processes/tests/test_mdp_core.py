import numpy as np
import pytest

from mdp_core import TabularMDP, discounted_return, gridworld, mc_value_estimate, uniform_policy
from mdp_core_solutions import (all_returns, always_up_values, bellman_contraction_ratio, mc_discounted_visits,
                                successor_matrix, two_state_values)

SUTTON_BARTO_FIG_4_1 = np.array([[0, -14, -20, -22],
                                 [-14, -18, -20, -20],
                                 [-20, -20, -18, -14],
                                 [-22, -20, -14, 0]], dtype=float)


def random_mdp(S=6, A=3, gamma=0.9, seed=0):
    rng = np.random.default_rng(seed)
    P = rng.random((S, A, S))
    P /= P.sum(axis=2, keepdims=True)
    return TabularMDP(P, rng.normal(size=(S, A)), gamma)


def random_policy(S, A, seed=1):
    pi = np.random.default_rng(seed).random((S, A))
    return pi / pi.sum(axis=1, keepdims=True)


def test_rejects_bad_transition_matrix():
    with pytest.raises(ValueError):
        TabularMDP(np.ones((2, 1, 2)), np.zeros((2, 1)), 0.9)


def test_gridworld_matches_sutton_barto():
    mdp = gridworld()
    v = mdp.evaluate_exact(uniform_policy(16, 4))
    assert np.allclose(v.reshape(4, 4), SUTTON_BARTO_FIG_4_1, atol=1e-9)


def test_exact_value_satisfies_bellman_equation():
    mdp = random_mdp()
    pi = random_policy(6, 3)
    v = mdp.evaluate_exact(pi)
    q = mdp.q_from_v(v)
    assert np.allclose(v, (pi * q).sum(axis=1))
    P_pi, r_pi = mdp.policy_matrices(pi)
    assert np.allclose(v, r_pi + mdp.gamma * P_pi @ v)


def test_exact_value_matches_power_series():
    mdp = random_mdp(gamma=0.8, seed=3)
    pi = random_policy(6, 3, seed=4)
    P_pi, r_pi = mdp.policy_matrices(pi)
    series = sum(np.linalg.matrix_power(mdp.gamma * P_pi, k) @ r_pi for k in range(200))
    assert np.allclose(mdp.evaluate_exact(pi), series, atol=1e-10)


def test_monte_carlo_agrees_with_exact():
    mdp = gridworld()
    pi = uniform_policy(16, 4)
    v = mdp.evaluate_exact(pi)
    mean, se = mc_value_estimate(mdp, pi, 6, episodes=3000, seed=11)
    assert abs(mean - v[6]) < 4 * se


def test_discounted_return():
    assert discounted_return([1, 0, 2, -1], 0.5) == pytest.approx(1.375)
    assert discounted_return([], 0.9) == 0.0
    assert discounted_return([1, 1, 1], 1.0) == 3.0


# ---- exercises ----

def test_all_returns():
    assert np.allclose(all_returns([1, 0, 2, -1], 0.5), [1.375, 0.75, 1.5, -1.0])
    rewards = np.random.default_rng(0).normal(size=30)
    g = all_returns(rewards, 0.9)
    assert g[0] == pytest.approx(discounted_return(rewards, 0.9))
    assert np.allclose(g[:-1], rewards[:-1] + 0.9 * g[1:])


@pytest.mark.parametrize("gamma", [0.0, 0.3, 0.9, 0.99])
def test_two_state_closed_form(gamma):
    P = np.array([[0.5, 0.5], [1.0, 0.0]])
    v = np.linalg.solve(np.eye(2) - gamma * P, [2.0, 0.0])
    assert np.allclose(two_state_values(gamma), v)


def test_always_up_policy():
    with pytest.raises(np.linalg.LinAlgError):
        always_up_values(1.0)
    v = always_up_values(0.9).reshape(4, 4)
    assert v[0, 1] == pytest.approx(-10) and v[3, 2] == pytest.approx(-10)
    assert v[1, 0] == pytest.approx(-1) and v[2, 0] == pytest.approx(-1.9) and v[3, 0] == pytest.approx(-2.71)


def test_successor_matrix():
    mdp = random_mdp(S=4, A=2, gamma=0.7, seed=5)
    pi = random_policy(4, 2, seed=6)
    P_pi, r_pi = mdp.policy_matrices(pi)
    M = successor_matrix(P_pi, 0.7)
    assert np.allclose(M.sum(axis=1), 1 / (1 - 0.7))
    assert np.allclose(M @ r_pi, mdp.evaluate_exact(pi))
    est = mc_discounted_visits(P_pi, 0, 0.7, episodes=3000, horizon=40, seed=2)
    assert np.allclose(est, M[0], atol=0.08)


def test_bellman_operator_is_gamma_contraction():
    mdp = random_mdp(gamma=0.85, seed=7)
    pi = random_policy(6, 3, seed=8)
    rng = np.random.default_rng(9)
    ratios = [bellman_contraction_ratio(mdp, pi, rng.normal(size=6) * 10, rng.normal(size=6)) for _ in range(200)]
    assert max(ratios) <= 0.85 + 1e-12
