import numpy as np
import pytest
import torch

from offline_rl import (OfflineGrid, bc_compounding_cost, behaviour_cloning, collect_dataset, coverage, cql_penalty,
                        cql_tabular_target, expert_policy, fitted_q_iteration, greedy_returns, net_policy,
                        optimal_q, overestimation_report, q_table, sampled_returns, uniform_policy)
from offline_rl_solutions import (cql_penalty_gradient, cql_single_state_minimiser, empirical_model_value_iteration,
                                  importance_estimates, simulate_bc_cost, tabular_fqi)

GAMMA = 0.95
KW = dict(iterations=20, inner_steps=50)


@pytest.fixture(scope="module")
def world():
    env = OfflineGrid()
    Qs = optimal_q(env, GAMMA)
    narrow = collect_dataset(env, uniform_policy((1, 2)), 60, seed=0)
    wide = collect_dataset(env, uniform_policy(), 60, seed=0)
    return env, Qs, narrow, wide


def test_optimal_q_matches_manhattan_distance_formula():
    env = OfflineGrid()
    Q = optimal_q(env, GAMMA)
    for s in range(env.n_states - 1):
        r, c = divmod(s, env.n)
        d = (env.n - 1 - r) + (env.n - 1 - c)
        assert Q[s].max() == pytest.approx(-(1 - GAMMA**d) / (1 - GAMMA))


def test_dataset_shapes_and_coverage(world):
    env, _, narrow, wide = world
    assert narrow["s"].shape == narrow["a"].shape == narrow["r"].shape == narrow["s2"].shape == narrow["done"].shape
    N = coverage(narrow)
    assert N[:, 0].sum() == 0 and N[:, 3].sum() == 0 and N[:, 1].sum() > 0 and N[:, 2].sum() > 0
    assert (coverage(wide) > 0).mean() > 0.9
    assert narrow["done"].sum() == 60            # every episode reaches the goal and only then terminates


def test_goal_is_terminal_but_time_limit_is_not():
    env = OfflineGrid(n=5, max_steps=3)
    s = env.reset(0)
    for _ in range(3):
        s, r, done, trunc = env.step(0)          # bump into the top wall
    assert not done and trunc


def test_cql_penalty_nonnegative_and_gradient_matches_closed_form():
    torch.manual_seed(0)
    q = torch.randn(7, 4, dtype=torch.float64, requires_grad=True)
    a = torch.randint(0, 4, (7,))
    pen = cql_penalty(q, a)
    assert pen >= 0
    pen.backward()
    assert q.grad.numpy() == pytest.approx(cql_penalty_gradient(q.detach().numpy(), a.numpy()), abs=1e-12)


def test_unsupported_action_only_gets_pushed_down():
    q = np.array([[0.5, 1.0, -0.2, 0.3]])
    g = cql_penalty_gradient(q, np.array([1]))
    assert g[0, 1] < 0 and (g[0, [0, 2, 3]] > 0).all()


def test_cql_tabular_fixed_point_matches_numerical_minimiser():
    bellman, mu, pi_beta = np.array([1.0, 0.5, -0.3]), np.array([0.6, 0.3, 0.1]), np.array([0.2, 0.5, 0.3])
    numeric = cql_single_state_minimiser(bellman, mu, pi_beta, alpha=0.7)
    assert numeric == pytest.approx(cql_tabular_target(bellman, mu, pi_beta, 0.7), abs=1e-3)
    assert cql_tabular_target(bellman, pi_beta, pi_beta, 0.7) == pytest.approx(bellman)


def test_bc_compounding_cost_matches_simulation_and_is_quadratic():
    assert bc_compounding_cost(0.02, 40) == pytest.approx(simulate_bc_cost(0.02, 40, n=200000, seed=1), rel=0.02)
    small = bc_compounding_cost(0.001, 100)
    assert small == pytest.approx(0.001 * 100 * 101 / 2, rel=0.05)
    assert bc_compounding_cost(0.001, 200) / small == pytest.approx(4.0, rel=0.1)


def test_importance_sampling_is_unbiased_on_a_bandit():
    rng = np.random.default_rng(0)
    beta, pi, means = np.array([0.7, 0.2, 0.1]), np.array([0.1, 0.3, 0.6]), np.array([0.0, 1.0, 2.0])
    actions = rng.choice(3, size=200000, p=beta)
    rewards = means[actions] + rng.normal(size=actions.size)
    ordinary, weighted = importance_estimates(actions, rewards, pi, beta)
    truth = float(pi @ means)
    assert ordinary == pytest.approx(truth, abs=0.05) and weighted == pytest.approx(truth, abs=0.05)


def test_tabular_fqi_equals_value_iteration_on_the_empirical_model(world):
    env, _, _, _ = world
    data = collect_dataset(env, uniform_policy(), 600, seed=2)
    live = np.arange(env.n_states) != env.goal
    assert (coverage(data)[live] > 0).all()
    a = tabular_fqi(data, env.n_states, 4, GAMMA, 80)[live]
    b = empirical_model_value_iteration(data, env.n_states, 4, GAMMA, 80)[live]
    assert a == pytest.approx(b, abs=1e-9)


def test_fqi_on_wide_data_is_optimal(world):
    env, Qs, _, wide = world
    net = fitted_q_iteration(env, wide, GAMMA, seed=0, **KW)
    assert greedy_returns(env, net_policy(env, net)).mean() == pytest.approx(greedy_returns(env, lambda s: int(Qs[s].argmax())).mean())


def test_fqi_fails_and_cql_succeeds_on_narrow_data(world):
    env, Qs, narrow, _ = world
    opt = greedy_returns(env, lambda s: int(Qs[s].argmax())).mean()
    plain = fitted_q_iteration(env, narrow, GAMMA, seed=0, **KW)
    cons = fitted_q_iteration(env, narrow, GAMMA, cql_alpha=1.0, seed=0, **KW)
    assert greedy_returns(env, net_policy(env, plain)).mean() < opt - 15
    assert greedy_returns(env, net_policy(env, cons)).mean() == pytest.approx(opt)
    rep_plain, rep_cons = (overestimation_report(env, n, narrow, Qs) for n in (plain, cons))
    assert rep_plain["mean gap, pairs not in data"] > 0 > rep_cons["mean gap, pairs not in data"]


def test_behaviour_cloning_copies_the_behaviour(world):
    env, Qs, narrow, wide = world
    expert = collect_dataset(env, expert_policy(Qs, 0.1), 60, seed=0)
    bc_expert = behaviour_cloning(env, expert, seed=0)
    bc_wide = behaviour_cloning(env, wide, seed=0)
    assert sampled_returns(env, bc_expert, repeats=5) > -6
    assert sampled_returns(env, bc_wide, repeats=5) < -15           # it copies a random policy
    assert q_table(env, bc_expert).shape == (25, 4)
