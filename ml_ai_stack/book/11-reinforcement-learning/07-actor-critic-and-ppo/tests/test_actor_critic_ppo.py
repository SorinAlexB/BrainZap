import numpy as np
import pytest
import torch

from actor_critic_ppo import (ActorCritic, GridWorld, RandomWalk, collect, gae, gae_direct, greedy_return,
                              lambda_return, one_hot, ppo_clip_objective, ppo_policy_loss, train)
from actor_critic_ppo_solutions import (gae_special_cases, lambda_return_stats, lives_lost_episodes, ppo_gradient_wrt_ratio,
                                        surrogate_gradients_agree, td_errors, timeout_advantages)

rng = np.random.default_rng(0)


@pytest.mark.parametrize("gamma,lam", [(0.99, 0.95), (1.0, 1.0), (0.9, 0.0), (0.97, 0.5)])
def test_gae_recursion_matches_direct_sum(gamma, lam):
    r, v = rng.normal(size=12), rng.normal(size=12)
    assert gae(r, v, 0.7, gamma, lam) == pytest.approx(gae_direct(r, v, 0.7, gamma, lam), abs=1e-10)


@pytest.mark.parametrize("lam", [0.0, 0.3, 0.95, 1.0])
def test_gae_plus_value_is_the_lambda_return(lam):
    r, v = rng.normal(size=9), rng.normal(size=9)
    assert gae(r, v, -0.4, 0.95, lam) + v == pytest.approx(lambda_return(r, v, -0.4, 0.95, lam), abs=1e-10)


def test_gae_special_cases():
    r, v = rng.normal(size=8), rng.normal(size=8)
    a0, a1, delta, mc = gae_special_cases(r, v, 0.0, 0.9)
    assert a0 == pytest.approx(delta) and a1 == pytest.approx(mc)


def test_hand_example_from_the_solutions():
    a0, a1, delta, mc = gae_special_cases([0, 0, 1], [0.5, 0.6, 0.8], 0.0, 1.0)
    assert delta == pytest.approx([0.1, 0.2, 0.2]) and a1 == pytest.approx([0.5, 0.4, 0.2])


def test_gae_is_exact_with_the_true_value_function_in_expectation():
    # with the true V of the random walk, every lambda-return has mean V(start) = 0.5
    for lam, (mean, _) in zip([0.0, 0.5, 1.0], lambda_return_stats([0.0, 0.5, 1.0], 0.0, 20000, seed=1)):
        assert mean == pytest.approx(0.5, abs=0.01)


def test_critic_error_biases_low_lambda_more():
    stats = lambda_return_stats([0.0, 0.5, 1.0], 0.2, 20000, seed=1)
    bias = [m - 0.5 for m, _ in stats]
    assert abs(bias[0]) > abs(bias[1]) > abs(bias[2]) and bias[0] == pytest.approx(0.2, abs=0.01)
    assert abs(bias[2]) < 0.01 and stats[0][1] < stats[2][1]


def test_timeout_needs_a_bootstrap():
    good, bad = timeout_advantages([-1.0, -1.0, -1.0], [-5.0, -4.0, -3.0], -2.0, 1.0, 0.95)
    assert not np.allclose(good, bad)
    assert good[-1] == pytest.approx(-1.0 + (-2.0) - (-3.0))
    assert bad[-1] == pytest.approx(-1.0 - (-3.0))


@pytest.mark.parametrize("adv,ratio,expected", [
    (1.0, 1.0, 1.0), (1.0, 1.5, 0.0), (1.0, 0.5, 1.0),       # A > 0: no gradient once r > 1 + eps
    (-1.0, 1.0, -1.0), (-1.0, 0.5, 0.0), (-1.0, 1.5, -1.0),  # A < 0: no gradient once r < 1 - eps
])
def test_clipping_gradient_regions(adv, ratio, expected):
    assert ppo_gradient_wrt_ratio(ratio, adv, 0.2) == pytest.approx(expected)


def test_clipped_objective_is_a_pessimistic_bound():
    logp_old = torch.zeros(1000)
    logp_new = torch.randn(1000) * 0.5
    adv = torch.randn(1000)
    unclipped = torch.exp(logp_new - logp_old) * adv
    assert (ppo_clip_objective(logp_new, logp_old, adv, 0.2) <= unclipped + 1e-7).all()


def test_ppo_loss_equals_minus_advantage_at_the_old_policy_and_gradients_agree():
    logp = torch.randn(5)
    adv = torch.randn(5)
    assert float(ppo_policy_loss(logp, logp, adv, 0.2)) == pytest.approx(-float(adv.mean()), abs=1e-6)
    assert surrogate_gradients_agree(seed=3) < 1e-12


def test_td_errors_and_one_hot():
    assert td_errors([1.0, 2.0], [0.5, 1.0], 0.0, 1.0) == pytest.approx([1.0 + 1.0 - 0.5, 2.0 - 1.0])
    assert one_hot([0, 2], 3).tolist() == [[1, 0, 0], [0, 0, 1]]


def test_collect_bootstraps_only_on_truncation():
    env = GridWorld(max_steps=3)  # the goal is 6 steps away: every episode is cut off
    torch.manual_seed(0)
    ac = ActorCritic(env.n_states, env.n_actions)
    gen = torch.Generator().manual_seed(0)
    batch, totals = collect(env, ac, 2, 0.99, 0.95, gen)
    assert totals == [-3.0, -3.0] and len(batch["adv"]) == 6
    assert batch["obs"].shape == (6, 16)


def test_ppo_learns_the_gridworld():
    env = GridWorld()
    ac, hist = train(env, "ppo", iterations=40, seed=0)
    assert np.mean(hist["return"][-5:]) > -8
    assert greedy_return(env, ac) == -6.0
    assert 0.0 <= hist["clip_frac"][-1] <= 1.0


def test_unclipped_reuse_drifts_further_than_clipped():
    env = GridWorld()
    kw = dict(iterations=10, epochs=20, lr=1e-2, seed=0)
    _, clipped = train(env, "ppo", eps=0.2, **kw)
    _, free = train(env, "ppo", eps=1e9, **kw)
    assert np.mean(free["kl"]) > np.mean(clipped["kl"])
    assert np.mean(clipped["clip_frac"]) > 0.0


def test_random_walk_episode_shapes():
    s, r = RandomWalk(0).episode()
    assert len(s) == len(r) and sum(r) in (0.0, 1.0)


def test_lives_lost_episodes():
    assert lives_lost_episodes([3, 3, 2, 2, 2, 1, 0]) == (3, [2, 5, 6])
    assert lives_lost_episodes([3, 3, 3]) == (1, [2])
    assert lives_lost_episodes([2, 1, 1, 1]) == (2, [1, 3])
