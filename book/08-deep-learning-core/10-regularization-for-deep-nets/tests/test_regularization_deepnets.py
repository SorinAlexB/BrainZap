import numpy as np
import pytest
import torch
import torch.nn.functional as F

from regularization_deepnets import (EarlyStopping, digits_small, dropout_backward, dropout_forward, log_softmax,
                                     random_shift, smoothed_cross_entropy, smoothed_targets, train_digits)


def test_dropout_expectation_and_values():
    rng = np.random.default_rng(0)
    x = np.full((200_000,), 3.0)
    out, mask = dropout_forward(x, 0.4, rng)
    assert out.mean() == pytest.approx(3.0, abs=0.02)             # E[out] = x
    np.testing.assert_allclose(np.unique(out), [0.0, 3.0 / 0.6])
    assert (out == 0).mean() == pytest.approx(0.4, abs=0.01)
    assert out.var() == pytest.approx(9.0 * 0.4 / 0.6, rel=0.03)  # Var = x^2 p / (1-p)


def test_dropout_eval_and_p_zero_are_identity_and_invalid_p():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4, 5))
    assert dropout_forward(x, 0.5, rng, training=False)[0] is x
    np.testing.assert_array_equal(dropout_forward(x, 0.0, rng)[0], x)
    with pytest.raises(ValueError):
        dropout_forward(x, 1.0, rng)


def test_dropout_backward_matches_autograd():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(6, 7)); dout = rng.normal(size=(6, 7))
    out, mask = dropout_forward(x, 0.3, rng)
    tx = torch.tensor(x, requires_grad=True)
    (tx * torch.tensor(mask)).backward(torch.tensor(dout))
    np.testing.assert_allclose(dropout_backward(dout, mask), tx.grad.numpy())


def test_smoothed_targets_sum_to_one():
    q = smoothed_targets(np.array([0, 2]), 4, 0.2)
    np.testing.assert_allclose(q.sum(axis=1), 1)
    np.testing.assert_allclose(q[0], [0.85, 0.05, 0.05, 0.05])


@pytest.mark.parametrize("eps", [0.0, 0.1, 0.3])
def test_smoothed_cross_entropy_matches_torch(eps):
    rng = np.random.default_rng(2)
    z = rng.normal(size=(9, 5)); y = rng.integers(0, 5, size=9)
    tz = torch.tensor(z, requires_grad=True)
    tl = F.cross_entropy(tz, torch.tensor(y), label_smoothing=eps)
    tl.backward()
    loss, dz = smoothed_cross_entropy(z, y, eps)
    assert loss == pytest.approx(tl.item(), abs=1e-12)
    np.testing.assert_allclose(dz, tz.grad.numpy(), atol=1e-12)


def test_smoothed_loss_has_interior_minimum():
    # with smoothing the loss is minimized at a finite logit margin, not at infinity
    y = np.array([0]); margins = np.linspace(0.5, 12, 400)
    losses = [smoothed_cross_entropy(np.array([[m, 0.0, 0.0]]), y, 0.1)[0] for m in margins]
    best = margins[int(np.argmin(losses))]
    assert 3 < best < 8
    assert log_softmax(np.array([[1000.0, 0.0]])).max() <= 0


def test_early_stopping_restores_best():
    es = EarlyStopping(patience=3)
    losses = [1.0, 0.8, 0.7, 0.75, 0.74, 0.76, 0.5]
    stopped_at = None
    for i, v in enumerate(losses):
        if es.step(v, {"epoch": i}):
            stopped_at = i
            break
    assert stopped_at == 5 and es.best == 0.7 and es.best_epoch == 2 and es.best_state == {"epoch": 2}


def test_early_stopping_state_is_a_copy_and_min_delta():
    state = {"w": [1]}
    es = EarlyStopping(patience=2, min_delta=0.1)
    es.step(1.0, state); state["w"].append(2)
    assert es.best_state == {"w": [1]}
    assert not es.step(0.95, state) and es.best == 1.0          # improvement smaller than min_delta
    assert es.step(0.96, state)


def test_random_shift_preserves_pixel_sum_when_interior_and_shape():
    rng = np.random.default_rng(3)
    imgs = np.zeros((50, 8, 8)); imgs[:, 3:5, 3:5] = 1.0         # content far from the border
    out = random_shift(imgs, rng, 1)
    assert out.shape == imgs.shape
    np.testing.assert_allclose(out.sum(axis=(1, 2)), 4.0)
    assert any(not np.array_equal(o, i) for o, i in zip(out, imgs))
    np.testing.assert_array_equal(random_shift(imgs, rng, 0), imgs)


def test_train_digits_runs_and_regularizers_change_things():
    data = digits_small(n_train=100, n_val=100)
    base = train_digits(epochs=15, data=data)
    wd = train_digits(optimizer="adamw", weight_decay=5.0, epochs=15, data=data)
    assert base["train_acc"] > 0.8 and base["test_acc"] > 0.7
    assert wd["weight_norm"] < base["weight_norm"]
    es = train_digits(epochs=60, early_stopping=3, data=data)
    assert es["epochs_run"] <= 60 and es["best_epoch"] is not None


# ---- solutions ----
from deepreg_solutions import (adam_l2_vs_decay_gap, dropout_moments, numeric_optimal_margin,  # noqa: E402
                                      optimal_margin, sgd_l2_vs_decay_gap)


def test_solution_dropout_moments():
    (m, v), (tm, tv) = dropout_moments(2.0, 0.5)
    assert m == pytest.approx(tm, abs=0.02) and v == pytest.approx(tv, rel=0.02)


def test_solution_sgd_l2_equals_decay_but_adam_does_not():
    assert sgd_l2_vs_decay_gap() < 1e-12
    assert adam_l2_vs_decay_gap() > 1e-3


@pytest.mark.parametrize("k,eps", [(3, 0.1), (10, 0.1), (10, 0.3)])
def test_solution_optimal_margin(k, eps):
    assert numeric_optimal_margin(k, eps) == pytest.approx(optimal_margin(k, eps), abs=1e-3)
    assert optimal_margin(k, 0.0) == float("inf")


# ---------- MC dropout and max-norm ----------

def test_mc_dropout_with_p_zero_equals_deterministic_output():
    from torch import nn
    from regularization_deepnets import mc_predict
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(6, 8), nn.ReLU(), nn.Dropout(0.0), nn.Linear(8, 3))
    X = torch.randn(20, 6)
    mean, std = mc_predict(net, X, T=10)
    with torch.no_grad():
        det = torch.softmax(net.eval()(X), dim=1)
    assert torch.allclose(mean, det, atol=1e-6) and float(std.max()) < 1e-6


def test_mc_dropout_is_stochastic_and_helper_leaves_batchnorm_in_eval():
    from torch import nn
    from regularization_deepnets import enable_mc_dropout, mc_predict
    net = nn.Sequential(nn.Linear(6, 8), nn.BatchNorm1d(8), nn.ReLU(), nn.Dropout(0.5), nn.Linear(8, 3))
    enable_mc_dropout(net)
    assert net[1].training is False and net[3].training is True and net[0].training is False
    rm = net[1].running_mean.clone()
    X = torch.randn(32, 6)
    mean, std = mc_predict(net, X, T=20)
    assert torch.equal(net[1].running_mean, rm)                      # BN statistics untouched
    assert float(std.max()) > 0.01 and torch.allclose(mean.sum(1), torch.ones(32), atol=1e-5)
    assert net.training is False                                      # mc_predict restores evaluation mode


def test_nll_and_ece_hand_cases():
    from regularization_deepnets import nll, top_label_ece
    p = torch.tensor([[0.9, 0.1], [0.8, 0.2], [0.3, 0.7], [0.6, 0.4]])
    y = torch.tensor([0, 1, 1, 1])
    assert np.isclose(nll(p, y), -np.mean(np.log([0.9, 0.2, 0.7, 0.4])), atol=1e-6)
    # confidences .9, .8, .7, .6 -> bins (.8,.9], (.7,.8], (.6,.7], (.5,.6]; correct = 1, 0, 1, 0
    expected = (abs(1 - 0.9) + abs(0 - 0.8) + abs(1 - 0.7) + abs(0 - 0.6)) / 4
    assert np.isclose(top_label_ece(p, y), expected, atol=1e-6)
    sure = torch.eye(3)
    assert top_label_ece(sure, torch.arange(3)) == 0.0


def test_max_norm_clips_large_rows_and_leaves_small_rows_alone():
    from torch import nn
    from regularization_deepnets import apply_max_norm, max_norm_scratch
    rng = np.random.default_rng(0)
    W = rng.normal(size=(7, 5)) * np.array([[0.05], [1], [2], [3], [0.1], [5], [0.2]])
    out = max_norm_scratch(W, 1.0)
    norms, before = np.linalg.norm(out, axis=1), np.linalg.norm(W, axis=1)
    assert np.all(norms <= 1.0 + 1e-6)
    small = before <= 1.0
    assert np.array_equal(out[small], W[small])
    assert np.allclose(np.linalg.norm(out[~small], axis=1), 1.0)
    # direction is preserved
    assert np.allclose(out[~small] / norms[~small, None], W[~small] / before[~small, None])
    lin = nn.Linear(5, 7)
    lin.weight.data = torch.tensor(W, dtype=torch.float32)
    apply_max_norm(nn.Sequential(lin), 1.0)
    assert lin.weight.norm(dim=1).max() <= 1.0 + 1e-6
    assert np.allclose(lin.weight.detach().numpy(), out, atol=1e-5)
    # a step of SGD followed by the projection keeps every norm within r
    lin.zero_grad()
    (lin(torch.randn(4, 5)) ** 2).sum().backward()
    torch.optim.SGD(lin.parameters(), lr=10.0).step()
    apply_max_norm(nn.Sequential(lin), 1.0)
    assert lin.weight.norm(dim=1).max() <= 1.0 + 1e-6


def test_max_norm_rescues_high_learning_rate_run():
    from regularization_deepnets import train_max_norm
    loss0, acc0, big0 = train_max_norm(lr=0.2, r=None, seed=0)
    loss1, acc1, big1 = train_max_norm(lr=0.2, r=1.0, seed=0)
    assert big1 <= 1.0 + 1e-5 < big0 and loss1 < loss0 and acc1 > acc0
