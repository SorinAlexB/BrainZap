import numpy as np
import pytest

from mc_td import (CliffWalking, RandomWalk, generate_episode, greedy_path, mc_prediction, rms_error, sarsa,
                   td0_prediction)
from mc_td_solutions import (batch_mc, batch_td, certainty_equivalence, expected_sarsa, first_visit_mc,
                             mc_error_from_td_errors, td_errors)


def test_random_walk_episodes_end_at_an_exit_with_correct_reward():
    env = RandomWalk(seed=1)
    for _ in range(50):
        ep = generate_episode(env)
        assert env.s in (0, 6)
        assert [r for _, r in ep[:-1]] == [0.0] * (len(ep) - 1)
        assert ep[-1][1] == (1.0 if env.s == 6 else 0.0)


def test_mc_sample_average_converges_to_true_values():
    V = mc_prediction(RandomWalk(seed=2), 4000, alpha=None)[-1]
    assert np.allclose(V[1:6], RandomWalk.true_values, atol=0.03)


def test_td0_with_small_step_converges_to_true_values():
    hist = td0_prediction(RandomWalk(seed=3), 4000, alpha=0.01)
    assert np.allclose(hist[-1, 1:6], RandomWalk.true_values, atol=0.05)
    assert hist[-1, 0] == 0 and hist[-1, 6] == 0


def test_td_beats_mc_on_random_walk():
    td = np.mean([rms_error(td0_prediction(RandomWalk(s), 50, 0.1))[-1] for s in range(30)])
    mc = np.mean([rms_error(mc_prediction(RandomWalk(s), 50, 0.02))[-1] for s in range(30)])
    assert td < mc


def test_cliff_dynamics():
    env = CliffWalking()
    assert env.reset() == 36
    s, r, done = env.step(1)                       # right from start: into the cliff
    assert (s, r, done) == (36, -100.0, False)
    s, r, done = env.step(3)                       # left from start: wall, stay
    assert (s, r, done) == (36, -1.0, False)
    env.s = 35                                     # just above the goal
    assert env.step(2) == (47, -1.0, True)


def test_sarsa_learns_safe_path():
    env = CliffWalking()
    Q, totals = sarsa(env, 500, seed=0)
    path = greedy_path(env, Q)
    assert path[-1] == env.goal
    assert len(path) - 1 > 13                      # not the risky edge path
    assert not any(env.is_cliff(s) for s in path)
    # the edge row just above the cliff is avoided in the middle of the grid
    assert not any(s in path for s in range(26, 33))
    assert totals[-100:].mean() > -40


# ---- exercises ----

def test_td_error_example():
    V = np.full(7, 0.5)
    V[[0, 6]] = 0
    d = td_errors([3, 4, 5, 6], [0.0, 0.0, 1.0], V)
    assert np.allclose(d, [0.0, 0.0, 0.5])


def test_mc_error_is_sum_of_td_errors():
    rng = np.random.default_rng(0)
    V = rng.normal(size=7)
    states = [3, 4, 3, 2, 1, 2, 3, 4, 5, 6]
    rewards = rng.normal(size=len(states) - 1)
    gamma = 0.9
    G = np.zeros(len(rewards))
    g = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        g = rewards[t] + gamma * g
        G[t] = g
    mc_err = G - V[np.array(states[:-1])]
    assert np.allclose(mc_error_from_td_errors(td_errors(states, rewards, V, gamma), gamma), mc_err)


def test_first_visit_mc():
    V = first_visit_mc(RandomWalk(seed=5), 4000)
    assert np.allclose(V[1:6], RandomWalk.true_values, atol=0.03)


def test_batch_td_is_certainty_equivalence_and_batch_mc_is_average_return():
    env = RandomWalk(seed=7)
    batch = [generate_episode(env) for _ in range(30)]
    V_td = batch_td(batch)
    V_ce = certainty_equivalence(batch)
    assert np.allclose(V_td[1:6], V_ce[1:6], atol=1e-6)
    V_mc = batch_mc(batch)
    # with gamma = 1 every visit's return is the episode's final reward, so the
    # every-visit average from C weights each episode by its number of visits to C
    visits = np.array([sum(s == 3 for s, _ in ep) for ep in batch])
    final = np.array([ep[-1][1] for ep in batch])
    assert V_mc[3] == pytest.approx((visits * final).sum() / visits.sum())
    # the two batch answers differ in general
    assert np.abs(V_mc[1:6] - V_td[1:6]).max() > 1e-3


def test_expected_sarsa_reaches_goal():
    env = CliffWalking()
    Q, totals = expected_sarsa(env, 300, seed=1)
    path = greedy_path(env, Q)
    assert path[-1] == env.goal and len(path) - 1 <= 17
    assert not any(env.is_cliff(s) for s in path)
