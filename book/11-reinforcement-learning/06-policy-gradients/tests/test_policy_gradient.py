import numpy as np
import pytest
import torch

from policy_gradient import (GridWorld, bandit_gradient_samples, exact_bandit_gradient, expected_return,
                             grad_log_softmax, greedy_episode_length, reinforce, returns_to_go, softmax,
                             train_bandit_reinforce)
from policy_gradient_solutions import (best_constant_baseline, compare_estimators, exact_gradient_autograd,
                                       expected_estimate, expected_estimate_with_baseline, score_function_gradient,
                                       total_variance)


def test_softmax_is_stable_and_sums_to_one():
    p = softmax(np.array([1000.0, 1001.0, 999.0]))
    assert np.isfinite(p).all() and p.sum() == pytest.approx(1.0)
    assert softmax(np.zeros((3, 4))).sum(axis=1) == pytest.approx(np.ones(3))


def test_grad_log_softmax_matches_autograd():
    theta = np.array([0.3, -1.2, 0.7, 0.0])
    for a in range(4):
        t = torch.tensor(theta, requires_grad=True)
        torch.log_softmax(t, 0)[a].backward()
        assert grad_log_softmax(theta, a) == pytest.approx(t.grad.numpy(), abs=1e-12)


def test_exact_bandit_gradient_matches_finite_differences_and_hand_example():
    means, theta = np.array([1.0, 0.5, 0.0]), np.array([0.2, -0.1, 0.3])
    h = 1e-6
    num = [(expected_return(theta + h * np.eye(3)[k], means) - expected_return(theta - h * np.eye(3)[k], means))
           / (2 * h) for k in range(3)]
    assert exact_bandit_gradient(theta, means) == pytest.approx(num, abs=1e-8)
    assert exact_bandit_gradient(np.zeros(2), np.array([1.0, 0.0])) == pytest.approx([0.25, -0.25])


def test_sampled_estimator_is_unbiased_with_and_without_baseline():
    means, theta, n = np.array([1.0, 0.5, 0.0]), np.array([0.2, -0.1, 0.3]), 100_000
    exact = exact_bandit_gradient(theta, means)
    for b in (0.0, expected_return(theta, means), 5.0):
        g = bandit_gradient_samples(theta, means, n, baseline=b, seed=3)
        se = g.std(axis=0) / np.sqrt(n)
        assert np.all(np.abs(g.mean(axis=0) - exact) < 5 * se)


def test_baseline_reduces_variance_when_rewards_are_shifted():
    means, theta = np.array([11.0, 10.5, 10.0]), np.array([0.2, -0.1, 0.3])
    plain = bandit_gradient_samples(theta, means, 50_000, 0.0, seed=1).var(axis=0).sum()
    based = bandit_gradient_samples(theta, means, 50_000, expected_return(theta, means), seed=1).var(axis=0).sum()
    assert based < plain / 10


def test_returns_to_go():
    assert returns_to_go([1.0, 1.0, 1.0], 0.5) == pytest.approx([1.75, 1.5, 1.0])
    assert returns_to_go([-1.0, -1.0], 1.0) == pytest.approx([-2.0, -1.0])
    assert len(returns_to_go([], 0.9)) == 0


def test_gridworld_dynamics():
    env = GridWorld()
    env.reset()
    assert env.step(0)[0] == 0                       # up from the top-left corner: wall
    assert env.step(1)[0] == 1 and env.step(2)[0] == 5
    env.s = env.goal - 1
    s, r, term, trunc = env.step(1)
    assert s == env.goal and r == -1.0 and term and not trunc


def test_train_bandit_reinforce_learns_best_arm():
    means = np.array([1.0, 0.5, 0.0])
    for baseline in ("none", "average"):
        _, p = train_bandit_reinforce(means, 2000, baseline=baseline, seed=0)
        assert p[-1] > 0.9


def test_reinforce_with_baseline_solves_gridworld():
    env = GridWorld()
    theta, _, totals = reinforce(env, 1000, baseline=True, seed=0)
    assert greedy_episode_length(env, theta) == 6
    assert totals[-100:].mean() > totals[:100].mean() + 5


# ---- exercises ----

def test_exercise1_expected_estimate_is_the_exact_gradient():
    means = np.array([3.0, 1.0, 0.0])
    assert exact_bandit_gradient(np.zeros(3), means) == pytest.approx([5 / 9, -1 / 9, -4 / 9])
    rng = np.random.default_rng(0)
    for _ in range(5):
        th = rng.normal(size=3)
        assert expected_estimate(th, means) == pytest.approx(exact_bandit_gradient(th, means), abs=1e-12)


def test_exercise2_variance_formula_and_best_baseline():
    means, theta, sigma = np.array([1.0, 0.5, 0.0]), np.array([0.2, -0.1, 0.3]), 1.0
    J = expected_return(theta, means)
    mc = bandit_gradient_samples(theta, means, 400_000, baseline=J, seed=0).var(axis=0).sum()
    assert total_variance(theta, means, J, sigma) == pytest.approx(mc, rel=0.02)
    b = best_constant_baseline(theta, means)
    grid = np.linspace(-2, 3, 501)
    assert total_variance(theta, means, b) <= min(total_variance(theta, means, g) for g in grid) + 1e-9
    assert abs(b - grid[np.argmin([total_variance(theta, means, g) for g in grid])]) < 0.01
    assert b != pytest.approx(J, abs=1e-6)


def test_exercise3_action_dependent_baseline_is_biased():
    means, theta = np.array([1.0, 0.5, 0.0]), np.array([0.2, -0.1, 0.3])
    pi = softmax(theta)
    exact = exact_bandit_gradient(theta, means)
    assert expected_estimate_with_baseline(theta, means, np.full(3, 7.0)) == pytest.approx(exact)
    b = np.array([0.0, 1.0, 2.0])
    bias = expected_estimate_with_baseline(theta, means, b) - exact
    assert bias == pytest.approx(-pi * (b - pi @ b))
    assert np.abs(bias).max() > 0.05
    assert expected_estimate_with_baseline(theta, means, means) == pytest.approx(np.zeros(3), abs=1e-12)


def test_exercise4_return_to_go_has_same_mean_and_lower_variance():
    out = compare_estimators(1500, seed=0)
    (m_go, v_go), (m_full, v_full) = out["to_go"], out["full"]
    assert v_go < v_full
    # both estimate the same gradient: compare the means to the noise level
    assert np.abs(m_go - m_full).max() < 5 * np.sqrt(v_full / 1500)


def test_exercise5_score_function_gradient_equals_autograd():
    rng = np.random.default_rng(0)
    theta = rng.normal(size=(3, 2))
    r1 = np.array([0.0, 1.0])
    r2 = np.array([[2.0, -1.0], [0.5, 3.0]])
    assert score_function_gradient(theta, r1, r2) == pytest.approx(exact_gradient_autograd(theta, r1, r2), abs=1e-10)
    assert np.abs(score_function_gradient(theta, r1, r2)).max() > 0.01
