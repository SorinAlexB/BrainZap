import numpy as np
import pytest
from scipy.optimize import linprog

from dp_rl import (FiniteMDP, bellman_optimality_residual, frozen_lake, greedy_policy, gridworld, policy_evaluation,
                   policy_iteration, value_iteration)
from dp_rl_solutions import (gauss_seidel_evaluation, max_success_probability, modified_policy_iteration,
                             q_value_iteration, theta_for_error)

DISTANCE_TO_EXIT = -np.array([[0, 1, 2, 3], [1, 2, 3, 2], [2, 3, 2, 1], [3, 2, 1, 0]], dtype=float)


def random_mdp(S=8, A=3, gamma=0.9, seed=0):
    rng = np.random.default_rng(seed)
    P = rng.random((S, A, S)) ** 3                 # skewed, so actions differ a lot
    P /= P.sum(axis=2, keepdims=True)
    return FiniteMDP(P, rng.normal(size=(S, A)), gamma)


def lp_values(mdp):
    S, A = mdp.n_states, mdp.n_actions
    A_ub = (mdp.gamma * mdp.P - np.eye(S)[:, None, :]).reshape(S * A, S)
    res = linprog(np.ones(S), A_ub=A_ub, b_ub=-mdp.R.reshape(-1), bounds=[(None, None)] * S, method="highs")
    assert res.success
    return res.x


def test_frozen_lake_transitions_are_distributions():
    lake = frozen_lake()
    assert np.allclose(lake.P.sum(axis=2), 1.0)
    assert lake.terminal.sum() == 5                # 4 holes and the goal
    assert np.all(lake.R >= 0) and np.all(lake.R <= 1)


def test_iterative_evaluation_matches_exact():
    mdp = random_mdp()
    pi = np.random.default_rng(1).dirichlet(np.ones(3), size=8)
    v, _ = policy_evaluation(mdp, pi, theta=1e-12)
    assert np.allclose(v, mdp.evaluate_exact(pi), atol=1e-9)
    v2, _ = policy_evaluation(mdp, pi, theta=1e-12, in_place=True)
    assert np.allclose(v2, v, atol=1e-9)


def test_gridworld_optimal_values_are_distances():
    grid = gridworld()
    _, v_pi, _ = policy_iteration(grid)
    v_vi, _, _ = value_iteration(grid)
    assert np.allclose(v_pi.reshape(4, 4), DISTANCE_TO_EXIT)
    assert np.allclose(v_vi.reshape(4, 4), DISTANCE_TO_EXIT)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_policy_and_value_iteration_agree_with_lp(seed):
    mdp = random_mdp(seed=seed)
    pi_pi, v_pi, _ = policy_iteration(mdp, theta=1e-12)
    v_vi, pi_vi, _ = value_iteration(mdp, theta=1e-12)
    assert np.allclose(v_pi, v_vi, atol=1e-8)
    assert np.allclose(v_vi, lp_values(mdp), atol=1e-6)
    assert np.allclose(mdp.evaluate_exact(pi_vi), v_vi, atol=1e-8)   # the greedy policy achieves v*


def test_frozen_lake_pi_equals_vi_and_satisfies_bellman():
    lake = frozen_lake()
    pi_pi, v_pi, rounds = policy_iteration(lake)
    v_vi, pi_vi, _ = value_iteration(lake)
    assert np.abs(v_pi - v_vi).max() < 1e-8
    assert np.array_equal(pi_pi, pi_vi)
    assert bellman_optimality_residual(lake, v_vi) < 1e-9
    assert np.allclose(lp_values(lake), v_vi, atol=1e-6)


def test_no_slip_lake_is_shortest_path():
    v, _, _ = value_iteration(frozen_lake(slippery=False))
    assert v[0] == pytest.approx(0.99 ** 5)


def test_policy_iteration_improves_monotonically():
    mdp = random_mdp(seed=4, gamma=0.95)
    pi = np.full((8, 3), 1 / 3)
    prev = mdp.evaluate_exact(pi)
    for _ in range(10):
        pi = greedy_policy(mdp, prev, old_pi=pi)
        v = mdp.evaluate_exact(pi)
        assert np.all(v >= prev - 1e-10)
        prev = v


def test_greedy_keeps_old_action_on_ties():
    grid = gridworld()
    old = np.zeros((16, 4))
    old[:, 3] = 1.0                                 # "left"
    pi = greedy_policy(grid, np.zeros(16), old_pi=old)   # all q values tie at -1
    assert np.array_equal(pi, old)


def test_value_iteration_error_bound():
    lake = frozen_lake()
    v_star, _, _ = value_iteration(lake, theta=1e-13)
    v = np.zeros(16)
    for k in range(1, 200):
        new = lake.q_from_v(v).max(axis=1)
        assert np.abs(new - v_star).max() <= 0.99 / 0.01 * np.abs(new - v).max() + 1e-12
        assert np.abs(new - v_star).max() <= 0.99 ** k * np.abs(v_star).max() + 1e-12
        v = new


# ---- exercises ----

def test_gauss_seidel_matches_and_is_faster():
    grid = gridworld()
    pi = np.full((16, 4), 0.25)
    v_gs, sweeps_gs = gauss_seidel_evaluation(grid, pi)
    v_sync, sweeps_sync = policy_evaluation(grid, pi)
    assert np.allclose(v_gs, grid.evaluate_exact(pi), atol=1e-7)
    assert sweeps_gs < sweeps_sync


def test_theta_for_error():
    assert theta_for_error(1e-3, 0.99) == pytest.approx(1e-3 * 0.01 / 0.99)
    lake = frozen_lake()
    v_star, _, _ = value_iteration(lake, theta=1e-13)
    v, _, _ = value_iteration(lake, theta=theta_for_error(1e-3, 0.99))
    assert np.abs(v - v_star).max() <= 1e-3


@pytest.mark.parametrize("m", [1, 3, 20])
def test_modified_policy_iteration(m):
    lake = frozen_lake()
    v_star, _, _ = value_iteration(lake, theta=1e-12)
    v, _, _ = modified_policy_iteration(lake, m, theta=1e-12)
    assert np.allclose(v, v_star, atol=1e-7)


def test_max_success_probability_is_14_over_17():
    assert max_success_probability() == pytest.approx(14 / 17, abs=1e-9)


def test_q_value_iteration():
    lake = frozen_lake()
    q, _ = q_value_iteration(lake, theta=1e-12)
    v_star, _, _ = value_iteration(lake, theta=1e-12)
    assert np.allclose(q.max(axis=1), v_star, atol=1e-8)
    assert np.allclose(q, lake.q_from_v(v_star), atol=1e-8)
