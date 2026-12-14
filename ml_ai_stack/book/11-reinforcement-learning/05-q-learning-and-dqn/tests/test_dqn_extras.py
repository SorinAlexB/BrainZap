import numpy as np
import pytest
import torch
from scipy.stats import chisquare

from dqn_extras import DuelingQNet, PrioritizedReplay, SumTree, train_dqn_plus
from q_learning import Corridor

torch.set_num_threads(1)


def test_sum_tree_total_equals_sum_of_priorities_after_updates():
    rng = np.random.default_rng(0)
    for cap in (1, 5, 8, 13):
        tree, ref = SumTree(cap), np.zeros(cap)
        for _ in range(200):
            i, p = int(rng.integers(cap)), float(rng.random() * 3)
            tree.update(i, p)
            ref[i] = p
            assert np.isclose(tree.total, ref.sum()) and np.isclose(tree.get(i), p)
        # every internal node equals the sum of its children
        for node in range(tree.size - 1):
            assert np.isclose(tree.tree[node], tree.tree[2 * node + 1] + tree.tree[2 * node + 2])


def test_sum_tree_find_matches_cumulative_sums():
    tree = SumTree(6)
    pri = [1.0, 0.0, 2.0, 0.5, 0.0, 3.0]
    for i, p in enumerate(pri):
        tree.update(i, p)
    cum = np.cumsum(pri)
    for v in np.linspace(0, tree.total - 1e-9, 200):
        assert tree.find(v) == int(np.searchsorted(cum, v, side="right"))
    assert tree.find(0.0) == 0 and tree.find(1.0) == 2               # priority-0 leaves are never returned


def test_sum_tree_sampling_frequency_is_proportional_to_priority():
    pri = np.array([1.0, 2.0, 3.0, 4.0, 0.5])
    tree = SumTree(5)
    for i, p in enumerate(pri):
        tree.update(i, p)
    rng = np.random.default_rng(0)
    n = 40_000
    draws = [tree.find(rng.random() * tree.total) for _ in range(n)]
    counts = np.bincount(draws, minlength=5)
    assert chisquare(counts, pri / pri.sum() * n).pvalue > 0.01


def make_buffer(n=20, alpha=1.0):
    buf = PrioritizedReplay(32, 2, alpha=alpha, seed=0)
    for i in range(n):
        buf.add(np.array([i, 0.0]), 0, 0.0, np.array([i + 1, 0.0]), False)
    return buf


def test_new_transitions_get_the_maximum_priority_and_updates_use_abs_td_error():
    buf = make_buffer(4, alpha=1.0)
    buf.update_priorities([0, 1, 2, 3], [0.5, -2.0, 0.1, 1.0])
    assert np.isclose(buf.tree.get(1), 2.0 + buf.eps) and buf.max_priority >= 2.0
    buf.add(np.zeros(2), 0, 0.0, np.zeros(2), False)
    assert np.isclose(buf.tree.get(4), buf.max_priority)


def test_buffer_sampling_follows_priorities_and_is_weights_correct():
    buf = make_buffer(10, alpha=1.0)
    pri = np.arange(1, 11, dtype=float)
    buf.update_priorities(np.arange(10), pri - buf.eps)
    seen = np.zeros(10)
    for _ in range(3000):
        (s, *_), idx, w = buf.sample(8, beta=1.0)
        seen += np.bincount(idx, minlength=10)
        p = pri[idx] / pri.sum()
        expected = (10 * p) ** -1.0
        assert torch.allclose(w, torch.tensor(expected / expected.max(), dtype=torch.float32), atol=1e-5)
        assert float(w.max()) == pytest.approx(1.0) and np.all(s[:, 0].numpy() == idx)    # row i holds transition i
    assert chisquare(seen, pri / pri.sum() * seen.sum()).pvalue > 0.001


def test_beta_zero_means_no_correction_and_beta_one_undoes_prioritisation():
    buf = make_buffer(10, alpha=1.0)
    buf.update_priorities(np.arange(10), np.arange(1, 11) - buf.eps)
    _, idx, w0 = buf.sample(16, beta=0.0)
    assert torch.allclose(w0, torch.ones(16))
    # with beta = 1 the expected gradient weight P(i) * w_i is the same for every transition
    _, idx, w1 = buf.sample(16, beta=1.0)
    p = (np.arange(1, 11) / 55.0)[idx]
    assert np.allclose(p * w1.numpy(), (p * w1.numpy())[0])


def test_dueling_output_equals_the_formula_and_mean_advantage_identifies_v():
    torch.manual_seed(0)
    net = DuelingQNet(5, 4, 16)
    x = torch.randn(7, 5)
    h = net.trunk(x)
    v, a = net.value(h), net.adv(h)
    assert torch.allclose(net(x), v + a - a.mean(1, keepdim=True), atol=1e-6)
    assert torch.allclose(net(x).mean(1, keepdim=True), v, atol=1e-5)            # V is the mean of Q over actions
    # (V + c, A - c) give the same Q for any c without the mean: the split is not identifiable
    c = 3.0
    assert torch.allclose(v + c + (a - c), v + a, atol=1e-5)
    # with the mean subtracted, shifting A by a constant changes nothing
    assert torch.allclose(v + (a + c) - (a + c).mean(1, keepdim=True), net(x), atol=1e-5)


@pytest.mark.parametrize("kw", [dict(), dict(prioritized=True), dict(dueling=True), dict(prioritized=True, dueling=True)])
def test_all_variants_learn_a_short_corridor(kw):
    env = Corridor(n=6)
    q, _, _ = train_dqn_plus(env, 1500, gamma=0.9, learning_starts=100, eps_duration=800, target_update=100, hidden=16, seed=0, **kw)
    with torch.no_grad():
        qs = q(torch.eye(6)[:5]).numpy()
    assert (qs.argmax(1) == 1).all() and np.abs(qs - env.optimal_q(0.9)).max() < 0.15
