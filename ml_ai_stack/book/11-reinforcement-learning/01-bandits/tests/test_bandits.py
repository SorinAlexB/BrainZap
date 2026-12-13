import math

import numpy as np
import pytest
from scipy import stats

from bandits import UCB1, BernoulliBandit, EpsilonGreedy, ThompsonBernoulli, cumulative_regret, run
from bandits_solutions import (GradientBandit, OptimisticGreedy, bernoulli_kl, constant_step_estimate,
                               epsilon_greedy_slope, lai_robbins_constant, recency_weights)

PROBS = [0.3, 0.5, 0.55, 0.6, 0.7]


def mean_final_regret(make_agent, steps=1500, runs=20):
    out = []
    for s in range(runs):
        arms, _ = run(BernoulliBandit(PROBS, seed=500 + s), make_agent(s), steps)
        out.append(cumulative_regret(PROBS, arms)[-1])
    return float(np.mean(out))


def test_bandit_rejects_bad_probs():
    with pytest.raises(ValueError):
        BernoulliBandit([0.5, 1.5])


def test_bandit_empirical_means():
    b = BernoulliBandit(PROBS, seed=3)
    for a, p in enumerate(PROBS):
        m = np.mean([b.pull(a) for _ in range(20_000)])
        assert m == pytest.approx(p, abs=0.015)   # about 4 standard errors


def test_incremental_mean_equals_numpy_mean():
    agent = EpsilonGreedy(1, eps=0.0)
    rewards = np.random.default_rng(0).normal(size=137)
    for r in rewards:
        agent.update(0, r)
    assert agent.values[0] == pytest.approx(rewards.mean(), abs=1e-12)


def test_epsilon_one_is_uniform():
    agent = EpsilonGreedy(4, eps=1.0, seed=1)
    counts = np.bincount([agent.select() for _ in range(40_000)], minlength=4)
    assert stats.chisquare(counts).pvalue > 0.001


def test_ucb1_plays_each_arm_once_then_uses_bonus():
    agent = UCB1(3)
    first = []
    for r in [0.0, 1.0, 0.0]:
        a = agent.select()
        first.append(a)
        agent.update(a, r)
    assert first == [0, 1, 2]
    assert np.allclose(agent.bonus(), math.sqrt(2) * np.sqrt(math.log(3) / np.ones(3)))
    assert agent.select() == 1                      # equal bonuses, best mean wins


def test_thompson_posterior_counts_successes_and_failures():
    ts = ThompsonBernoulli(2, seed=0)
    for arm, r in [(0, 1), (0, 1), (0, 0), (1, 0)]:
        ts.update(arm, r)
    assert ts.alpha.tolist() == [3, 1] and ts.beta.tolist() == [2, 2]
    assert ts.posterior_mean() == pytest.approx([0.6, 1 / 3])


def test_thompson_probability_matching():
    ts = ThompsonBernoulli(2, seed=4)
    ts.alpha[:] = [8, 5]
    ts.beta[:] = [4, 5]
    rng = np.random.default_rng(9)
    exact = np.mean(rng.beta(8, 4, 400_000) > rng.beta(5, 5, 400_000))
    picks = np.mean([ts.select() == 0 for _ in range(20_000)])
    assert picks == pytest.approx(exact, abs=0.015)


def test_regret_decomposition():
    arms, _ = run(BernoulliBandit(PROBS, seed=2), EpsilonGreedy(5, 0.2, seed=3), 700)
    gaps = max(PROBS) - np.array(PROBS)
    assert cumulative_regret(PROBS, arms)[-1] == pytest.approx(gaps @ np.bincount(arms, minlength=5))
    assert np.all(np.diff(cumulative_regret(PROBS, arms)) >= 0)


def test_ucb_and_thompson_beat_greedy():
    greedy = mean_final_regret(lambda s: EpsilonGreedy(5, 0.0, seed=s))
    ucb = mean_final_regret(lambda s: UCB1(5))
    ts = mean_final_regret(lambda s: ThompsonBernoulli(5, seed=s))
    assert ts < ucb < greedy


# ---- exercises ----

def test_epsilon_greedy_slope():
    assert epsilon_greedy_slope(PROBS, 0.1) == pytest.approx(0.017)


def test_recency_weights_sum_to_one_and_match_update():
    rng = np.random.default_rng(5)
    rewards, alpha, q0 = rng.normal(size=25), 0.1, 3.0
    w0, w = recency_weights(len(rewards), alpha)
    assert w0 + w.sum() == pytest.approx(1.0)
    assert constant_step_estimate(rewards, alpha, q0) == pytest.approx(w0 * q0 + w @ rewards)
    assert np.all(np.diff(w) > 0)                   # newer rewards weigh more


def test_optimistic_greedy_beats_plain_greedy():
    plain = mean_final_regret(lambda s: EpsilonGreedy(5, 0.0, seed=s))
    optimistic = mean_final_regret(lambda s: OptimisticGreedy(5, initial=1.0, seed=s))
    assert optimistic < 0.5 * plain


def test_gradient_bandit_learns_best_arm():
    agent = GradientBandit(5, alpha=0.1, seed=1)
    run(BernoulliBandit(PROBS, seed=2), agent, 5000)
    pi = agent.policy()
    assert pi.sum() == pytest.approx(1.0)
    assert np.argmax(pi) == 4 and pi[4] > 0.8


def test_bernoulli_kl_matches_scipy_and_lai_robbins():
    for p, q in [(0.3, 0.7), (0.6, 0.7), (0.0, 0.5), (1.0, 0.2)]:
        assert bernoulli_kl(p, q) == pytest.approx(stats.entropy([p, 1 - p], [q, 1 - q]))
    c = lai_robbins_constant(PROBS)
    by_hand = sum((0.7 - p) / bernoulli_kl(p, 0.7) for p in PROBS[:-1])
    assert c == pytest.approx(by_hand) and c > 0
