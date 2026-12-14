import numpy as np
import pytest
import torch

from cartpole import CartPole, accelerations
from dqn import ReplayBuffer, evaluate_policy, linear_schedule, mlp, td_targets, train_dqn
from q_learning import (CliffWalking, Corridor, epsilon_greedy, greedy_path, optimal_q_by_value_iteration,
                        q_learning, sarsa)
from q_learning_solutions import (dqn_loss_by_hand, double_vs_plain_targets, maximization_bias_episode_stats,
                                  online_return_by_epsilon, per_probabilities, per_weights, q_update)


def test_q_learning_finds_optimal_path_and_value():
    env = CliffWalking()
    Q, _ = q_learning(env, 500, seed=0)
    path = greedy_path(env, Q)
    assert len(path) - 1 == 13 and path[-1] == env.goal
    q_star = optimal_q_by_value_iteration(env)
    assert q_star[env.start].max() == pytest.approx(-13.0)
    assert Q[env.start].max() == pytest.approx(-13.0, abs=0.5)


def test_q_learning_online_return_is_worse_than_sarsa_with_exploration():
    env = CliffWalking()
    q = np.mean([q_learning(env, 400, seed=s)[1][-100:].mean() for s in range(5)])
    sa = np.mean([sarsa(env, 400, seed=s)[1][-100:].mean() for s in range(5)])
    assert q < sa
    Qs, _ = sarsa(env, 500, seed=0)
    assert len(greedy_path(env, Qs)) - 1 > 13


def test_q_update_matches_hand_computation():
    Q = np.array([[1.0, 3.0], [2.0, 5.0]])
    Qq = Q.copy()
    delta = q_update(Qq, 0, 1, -1.0, 1, False, 0.5, 0.9)
    assert delta == pytest.approx(0.5) and Qq[0, 1] == pytest.approx(3.25)
    Qs = Q.copy()
    q_update(Qs, 0, 1, -1.0, 1, False, 0.5, 0.9, a2=0)
    assert Qs[0, 1] == pytest.approx(1.9)
    Qt = Q.copy()
    q_update(Qt, 0, 1, -1.0, 1, True, 0.5, 0.9)             # terminal: target is r
    assert Qt[0, 1] == pytest.approx(3 + 0.5 * (-1 - 3))


def test_epsilon_greedy_breaks_ties_and_explores():
    Q = np.zeros((1, 4))
    rng = np.random.default_rng(0)
    assert len({epsilon_greedy(Q, 0, 0.0, rng) for _ in range(100)}) == 4      # ties are random
    Q[0, 2] = 1.0
    assert all(epsilon_greedy(Q, 0, 0.0, rng) == 2 for _ in range(50))
    assert len({epsilon_greedy(Q, 0, 1.0, rng) for _ in range(100)}) == 4


def test_replay_buffer_ring_behaviour():
    buf = ReplayBuffer(4, 1)
    for i in range(6):
        buf.add(np.array([i]), i, float(i), np.array([i + 1]), False)
    assert len(buf) == 4 and sorted(buf.s[:, 0]) == [2, 3, 4, 5]
    s, a, r, s2, d = buf.sample(10)
    assert s.shape == (10, 1) and set(a.tolist()) <= {2, 3, 4, 5}
    assert torch.equal(s2[:, 0], s[:, 0] + 1)


def test_td_targets_terminal_and_double():
    torch.manual_seed(0)
    online, target = mlp(3, 4, 8), mlp(3, 4, 8)
    s2 = torch.randn(6, 3)
    r, done = torch.randn(6), torch.tensor([1.0, 0, 0, 1, 0, 0])
    y = td_targets(target, r, s2, done, 0.9)
    assert torch.allclose(y[done == 1], r[done == 1])
    assert not y.requires_grad
    yd = td_targets(target, r, s2, done, 0.9, online_net=online)
    assert (yd <= y + 1e-6).all()                            # evaluating a chosen action never beats the max
    assert torch.allclose(td_targets(target, r, s2, done, 0.9, online_net=target), y)


def test_no_gradient_reaches_target_network():
    torch.manual_seed(1)
    online, target = mlp(4, 3, 8), mlp(4, 3, 8)
    batch = (torch.randn(5, 4), torch.tensor([0, 1, 2, 1, 0]), torch.randn(5), torch.randn(5, 4), torch.zeros(5))
    loss = dqn_loss_by_hand(online, target, batch, 0.99)
    loss.backward()
    assert all(p.grad is None for p in target.parameters())
    assert all(p.grad is not None for p in online.parameters())


def test_dqn_loss_by_hand_gradient_matches_library_targets():
    torch.manual_seed(2)
    online, target = mlp(4, 3, 8), mlp(4, 3, 8)
    s, a, r, s2, d = torch.randn(7, 4), torch.randint(0, 3, (7,)), torch.randn(7), torch.randn(7, 4), torch.zeros(7)
    dqn_loss_by_hand(online, target, (s, a, r, s2, d), 0.9).backward()
    g1 = [p.grad.clone() for p in online.parameters()]
    online.zero_grad()
    y = td_targets(target, r, s2, d, 0.9)
    ((online(s).gather(1, a.unsqueeze(1)).squeeze(1) - y) ** 2).mean().backward()
    for g, p in zip(g1, online.parameters()):
        assert torch.allclose(g, p.grad, atol=1e-6)


def test_linear_schedule():
    assert linear_schedule(1.0, 0.1, 100, 0) == 1.0
    assert linear_schedule(1.0, 0.1, 100, 50) == pytest.approx(0.55)
    assert linear_schedule(1.0, 0.1, 100, 500) == pytest.approx(0.1)


def test_corridor_optimal_q_matches_value_iteration():
    c = Corridor(6)
    q = c.optimal_q(0.9)
    v = q.max(axis=1)
    for s in range(5):                                       # Bellman optimality check
        right = 1.0 if s + 1 == 5 else 0.9 * v[s + 1]
        left = 0.9 * v[max(s - 1, 0)]
        assert q[s, 1] == pytest.approx(right) and q[s, 0] == pytest.approx(left)


def test_corridor_truncation_is_not_termination():
    c = Corridor(6, max_steps=3)
    c.reset()
    out = [c.step(0) for _ in range(3)]
    assert out[-1][2] is False and out[-1][3] is True


def test_dqn_learns_corridor_q_values():
    c = Corridor(6)
    net, _, _ = train_dqn(c, 3000, gamma=0.9, learning_starts=200, eps_duration=1500, target_update=200,
                          hidden=32, seed=0)
    with torch.no_grad():
        q = net(torch.eye(6)[:5]).numpy()
    assert np.abs(q - c.optimal_q(0.9)).max() < 0.05
    assert (q.argmax(axis=1) == 1).all()


def test_cartpole_physics_and_termination():
    env = CartPole(seed=0)
    obs = env.reset(seed=3)
    assert obs.shape == (4,) and np.abs(obs).max() <= 0.05
    # upright and still: a push to the right accelerates the cart right and tips the pole left
    xa, ta = accelerations([0, 0, 0, 0], 10.0)
    assert xa > 0 and ta < 0
    total, done = 0, False
    while not done:                                          # always pushing one way must fail quickly
        _, r, term, trunc = env.step(1)
        total += r
        done = term or trunc
    assert term and 5 <= total < 60


def test_dqn_improves_on_cartpole_quickly():
    net, returns, _ = train_dqn(CartPole(seed=0), 4000, gamma=0.99, hidden=64, learning_starts=500,
                                eps_duration=2000, target_update=250, train_every=2, seed=0)
    assert np.mean(returns[-10:]) > np.mean(returns[:20]) * 2
    assert np.mean(evaluate_policy(CartPole(), net, 3)) > 30


def test_solution_double_vs_plain():
    q_online = np.array([[1.0, 2.0], [3.0, 0.0]])
    q_target = np.array([[5.0, 1.0], [2.0, 2.0]])
    plain, double = double_vs_plain_targets(q_online, q_target, [0.0, 0.0], [0.0, 1.0], 1.0)
    assert plain.tolist() == [5.0, 0.0] and double.tolist() == [1.0, 0.0]


def test_solution_maximization_bias():
    q = np.mean([maximization_bias_episode_stats("q", seed=s) for s in range(20)])
    dq = np.mean([maximization_bias_episode_stats("double", seed=s) for s in range(20)])
    assert q > 0.25 and dq < q - 0.1


def test_solution_online_return_by_epsilon():
    out = online_return_by_epsilon([0.02, 0.2], episodes=300, seeds=3)
    assert out["q_learning"][1] < out["sarsa"][1] - 10
    assert out["q_learning"][1] < out["q_learning"][0]


def test_per_probabilities_and_weights_match_the_hand_computation():
    p = per_probabilities([0.5, 2, 0.1, 1], 0.6, eps=0.0)
    assert np.allclose(p, [0.1925, 0.4423, 0.0733, 0.2918], atol=1e-4) and np.isclose(p.sum(), 1)
    assert np.allclose(per_weights(p, 0.4), [0.6796, 0.4873, 1.0, 0.5754], atol=1e-4)
    w1 = per_weights(p, 1.0)
    assert np.allclose(p * w1, (p * w1)[0]) and np.allclose(per_weights(p, 0.0), 1.0)
    assert np.allclose(per_probabilities([0.5, 2, 0.1, 1], 0.0), 0.25)           # alpha = 0 is uniform
