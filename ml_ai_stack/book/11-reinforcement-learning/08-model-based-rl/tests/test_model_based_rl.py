import numpy as np
import pytest

from model_based_rl import (BlockingMaze, DynamicsMLP, Maze, Pendulum, collect_pendulum_data, dyna_maze, dyna_q,
                            evaluate_greedy, evaluate_policy, fit_dynamics, fit_tabular_model, q_learning_pass, random_shooting,
                            rollout_error, run_controller, sample_transitions, slippery_grid, value_iteration)
from model_based_rl_solutions import (count_model_error, linear_model_error, q_learning_steps, sample_model_planning,
                                      steps_until_bonus_exceeds)


def test_slippery_grid_is_a_valid_mdp_and_vi_solves_it():
    P, R, term = slippery_grid(4, 0.2)
    assert P.shape == (16, 4, 16) and np.allclose(P.sum(axis=2), 1.0) and term[-1] and not term[:-1].any()
    Q = value_iteration(P, R, term, 0.95)
    assert Q.shape == (16, 4)
    # Bellman optimality equation holds at the fixed point
    V = np.where(term, 0.0, Q.max(axis=1))
    assert Q == pytest.approx(R + 0.95 * P @ V, abs=1e-8)
    # the greedy policy's exact value equals the optimal value
    assert evaluate_greedy(P, R, term, 0.95, Q)[:-1] == pytest.approx(V[:-1], abs=1e-6)


def test_fitted_model_converges_to_the_truth():
    P, R, term = slippery_grid(4, 0.2)
    s, a, r, s2 = sample_transitions(P, R, 40000, seed=1)
    P_hat, R_hat, n_sa = fit_tabular_model(s, a, r, s2, 16, 4)
    assert np.allclose(P_hat.sum(axis=2), 1.0)
    assert np.abs(P_hat - P)[~term].max() < 0.05
    assert R_hat[~term] == pytest.approx(R[~term])


def test_unseen_pairs_are_self_loops():
    P_hat, R_hat, n_sa = fit_tabular_model(np.array([0]), np.array([1]), np.array([-1.0]), np.array([2]), 3, 2, unseen_reward=-5.0)
    assert n_sa[0, 1] == 1 and P_hat[0, 1, 2] == 1.0 and P_hat[1, 0, 1] == 1.0 and R_hat[1, 0] == -5.0


def test_count_error_scales_like_one_over_sqrt_n():
    e1, e4 = count_model_error(2000), count_model_error(8000)
    assert e1 / e4 == pytest.approx(2.0, rel=0.15)


def test_model_based_beats_one_pass_q_learning_on_the_same_data():
    P, R, term = slippery_grid(4, 0.2)
    s, a, r, s2 = sample_transitions(P, R, 1000, seed=0)
    P_hat, R_hat, _ = fit_tabular_model(s, a, r, s2, 16, 4, unseen_reward=-1.0)
    v_model = evaluate_greedy(P, R, term, 0.95, value_iteration(P_hat, R_hat, term, 0.95))[0]
    v_q1 = evaluate_greedy(P, R, term, 0.95, q_learning_pass(s, a, r, s2, term, 0.95, 0.1, 1, 16, 4))[0]
    v_opt = evaluate_greedy(P, R, term, 0.95, value_iteration(P, R, term, 0.95))[0]
    assert v_opt - 0.1 < v_model <= v_opt + 1e-9 and v_q1 < v_model - 3


def test_sample_model_planning_converges_to_optimal_q():
    P, R, term = slippery_grid(3, 0.2)
    Q_star = value_iteration(P, R, term, 0.95)
    err = [np.abs(sample_model_planning(P, R, term, 0.95, n, seed=0) - Q_star)[~term].max() for n in (10000, 120000)]
    assert err[1] < err[0] and err[1] < 0.3


def test_maze_shortest_path_and_walls():
    env = dyna_maze()
    assert env.shortest_path_length() == 14
    s = env.reset()
    assert s == env.cell(2, 0)
    s2, r, done = env.step(3)             # move right, free
    assert s2 == env.cell(2, 1) and not done
    s3, _, _ = env.step(3)                # blocked by the wall at (2, 2)
    assert s3 == s2
    assert BlockingMaze().shortest_path_length() > 0


def test_dyna_q_with_no_planning_is_q_learning():
    Q_dyna, _, _ = dyna_q(dyna_maze(), 3000, 0, seed=3)
    Q_ql = q_learning_steps(dyna_maze(), 3000, seed=3)
    assert Q_dyna == pytest.approx(Q_ql)


def test_planning_speeds_up_learning():
    def second_episode_steps(n):
        return np.mean([dyna_q(dyna_maze(), 20000, n, seed=s, max_episodes=3)[1][2] for s in range(5)])
    assert second_episode_steps(50) < second_episode_steps(5) < second_episode_steps(0)


def test_dyna_q_plus_adapts_after_the_gap_moves():
    def total(kappa):
        return np.mean([dyna_q(BlockingMaze(1000), 3000, 10, alpha=1.0, kappa=kappa, seed=s)[2][-1] for s in range(6)])
    assert total(1e-3) > total(0.0)


def test_bonus_threshold():
    assert steps_until_bonus_exceeds(1e-3, 0.05) == 2501
    assert 1e-3 * np.sqrt(2501) > 0.05 >= 1e-3 * np.sqrt(2500)


def test_linear_model_error_closed_form_and_growth():
    a, a_hat, x = 0.9, 0.95, 1.0
    xs, xh = x, x
    for _ in range(10):
        xs, xh = a * xs, a_hat * xh
    assert linear_model_error(a, a_hat, x, 10) == pytest.approx(abs(xs - xh))
    assert linear_model_error(1.1, 1.12, 1.0, 40) > 10 * linear_model_error(1.1, 1.12, 1.0, 10)
    assert linear_model_error(0.5, 0.52, 1.0, 40) < linear_model_error(0.5, 0.52, 1.0, 3)


@pytest.fixture(scope="module")
def learned_model():
    state, u, nxt = collect_pendulum_data(4000, seed=0)
    model, loss = fit_dynamics(state, u, nxt, epochs=250)
    return model, loss


def test_pendulum_dynamics_are_unstable_without_control():
    state = np.array([[0.1, 0.0]])
    for _ in range(40):
        state = Pendulum.step_batch(state, np.zeros(1))
    assert abs(state[0, 0]) > 0.5


def test_learned_dynamics_fit_one_step_and_error_grows_with_horizon(learned_model):
    model, loss = learned_model
    assert isinstance(model, DynamicsMLP) and loss < 1e-3
    rng = np.random.default_rng(7)
    s0 = np.stack([rng.uniform(-0.4, 0.4, 200), np.zeros(200)], axis=1)
    err = rollout_error(model.step_batch, Pendulum.step_batch, s0, rng.uniform(-6, 6, (200, 20)))
    assert err[0] < 0.02 and err[-1] > 10 * err[0]


def test_random_shooting_controls_the_pendulum_with_true_and_learned_models(learned_model):
    model, _ = learned_model
    rng = np.random.default_rng(0)
    none = np.mean([run_controller(lambda s: 0.0, 100, seed) for seed in range(3)])
    true = np.mean([run_controller(lambda s: random_shooting(Pendulum.step_batch, s, 15, 100, rng), 100, seed) for seed in range(3)])
    learned = np.mean([run_controller(lambda s: random_shooting(model.step_batch, s, 15, 100, rng), 100, seed) for seed in range(3)])
    assert true < none / 50 and learned < none / 50


def test_model_error_bound_holds_for_policy_evaluation():
    # ||V_hat - V|| <= (eps_r + gamma eps_P ||V||) / (1 - gamma), derived in the README
    P, R, term = slippery_grid(4, 0.2)
    gamma, pi = 0.9, np.full((16, 4), 0.25)
    V = evaluate_policy(P, R, term, gamma, pi)
    rng = np.random.default_rng(0)
    for n in (300, 3000):
        s, a, r, s2 = sample_transitions(P, R, n, seed=n)
        P_hat, R_hat, _ = fit_tabular_model(s, a, r, s2, 16, 4)
        V_hat = evaluate_policy(P_hat, R_hat, term, gamma, pi)
        eps_r = np.abs(R_hat - R)[~term].max()
        eps_p = np.abs(P_hat - P).sum(axis=2)[~term].max()
        bound = (eps_r + gamma * eps_p * np.abs(V).max()) / (1 - gamma)
        assert np.abs(V_hat - V).max() <= bound
