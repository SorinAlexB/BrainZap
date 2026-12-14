import math

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from training_recipes import (best_possible_double_softmax_loss, clip_global_norm, digits_tensors, evaluate, fit,
                              fit_regression, global_grad_norm, lr_range_test, make_mlp, softmax_before_cross_entropy,
                              suggest_lr, update_ratio, warmup_cosine)
from training_recipes_solutions import (accumulated_step, expected_initial_loss, initial_loss_ok, overfit_one_batch,
                                        warmup_linear)

torch.set_num_threads(1)
Xtr, ytr, Xva, yva = digits_tensors(n_train=1000)


def test_data_shapes_and_range():
    assert Xtr.shape == (1000, 64) and Xva.shape == (797, 64)
    assert Xtr.dtype == torch.float32 and ytr.dtype == torch.int64
    assert 0.0 <= float(Xtr.min()) and float(Xtr.max()) <= 1.0


def test_clip_matches_torch():
    net = make_mlp((16,))
    F.cross_entropy(net(Xtr[:32]), ytr[:32]).backward()
    saved = [p.grad.clone() for p in net.parameters()]
    n1 = clip_global_norm(list(net.parameters()), 0.05)
    ours = [p.grad.clone() for p in net.parameters()]
    for p, g in zip(net.parameters(), saved):
        p.grad = g.clone()
    n2 = torch.nn.utils.clip_grad_norm_(net.parameters(), 0.05).item()
    assert n1 == pytest.approx(n2, rel=1e-6)
    for a, p in zip(ours, net.parameters()):
        torch.testing.assert_close(a, p.grad, rtol=1e-5, atol=1e-7)
    assert global_grad_norm(list(net.parameters())) == pytest.approx(0.05, rel=1e-3)


def test_clip_leaves_small_gradients_alone():
    p = nn.Parameter(torch.zeros(3))
    p.grad = torch.tensor([0.3, 0.0, 0.4])
    assert clip_global_norm([p], 1.0) == pytest.approx(0.5)
    assert torch.equal(p.grad, torch.tensor([0.3, 0.0, 0.4]))


def test_warmup_cosine_values():
    assert warmup_cosine(0, 100, 10, 1.0) == pytest.approx(0.1)
    assert warmup_cosine(9, 100, 10, 1.0) == pytest.approx(1.0)
    assert warmup_cosine(10, 100, 10, 1.0) == pytest.approx(1.0)
    assert warmup_cosine(100, 100, 10, 1.0, min_lr=0.01) == pytest.approx(0.01)   # p = 1 is one step past the end
    mid = warmup_cosine(10 + 45, 100, 10, 1.0)
    assert mid == pytest.approx(0.5)                      # halfway through the cosine
    lrs = [warmup_cosine(t, 100, 10, 1.0) for t in range(10, 100)]
    assert all(a >= b for a, b in zip(lrs, lrs[1:]))      # monotone decay


def test_warmup_cosine_matches_torch_schedulers():
    T, W, base = 60, 6, 0.03
    opt = torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=base)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: warmup_cosine(t, T, W, 1.0))
    for t in range(T):
        assert opt.param_groups[0]["lr"] == pytest.approx(warmup_cosine(t, T, W, base), abs=1e-12)
        opt.step()
        sched.step()
    opt = torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=base)
    cos = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=T, eta_min=0.001)
    for t in range(T):
        assert opt.param_groups[0]["lr"] == pytest.approx(warmup_cosine(t, T, 0, base, min_lr=0.001), abs=1e-10)
        opt.step()
        cos.step()


def test_initial_loss_near_log_k():
    assert evaluate(make_mlp((64,)), Xva, yva)[0] == pytest.approx(math.log(10), rel=0.1)


def test_overfit_one_batch_reaches_zero_and_buggy_loss_cannot():
    x, y = Xtr[:16], ytr[:16]
    m = make_mlp((64,))
    h = fit(m, torch.optim.Adam(m.parameters(), lr=1e-2), x, y, steps=100)
    assert h["loss"][-1] < 1e-2 and evaluate(m, x, y)[1] == 1.0
    m = make_mlp((64,))
    h = fit(m, torch.optim.Adam(m.parameters(), lr=1e-2), x, y, steps=100, loss_fn=softmax_before_cross_entropy)
    assert min(h["loss"]) >= best_possible_double_softmax_loss(10) - 1e-6


def test_double_softmax_floor_is_attained_by_extreme_logits():
    logits = torch.full((1, 10), -50.0)
    logits[0, 3] = 50.0
    assert softmax_before_cross_entropy(logits, torch.tensor([3])).item() == pytest.approx(
        best_possible_double_softmax_loss(10), abs=1e-6)


def test_lr_range_test_shape_and_suggestion():
    lrs, losses = lr_range_test(lambda: make_mlp((32,)), lambda p, lr: torch.optim.Adam(p, lr=lr), Xtr, ytr,
                                lr_min=1e-5, lr_max=10.0, steps=60)
    assert len(lrs) == len(losses) <= 60 and np.all(np.diff(np.log(lrs)) > 0)
    assert lrs[0] == pytest.approx(1e-5)
    np.testing.assert_allclose(np.diff(np.log(lrs)), np.diff(np.log(lrs))[0], rtol=1e-6)   # geometric
    s = suggest_lr(lrs, losses)
    assert lrs[0] <= s * 10 <= lrs[-1]
    assert 1e-4 < s < 1.0


def test_lr_range_test_stops_on_divergence():
    lrs, losses = lr_range_test(lambda: make_mlp((32,)), lambda p, lr: torch.optim.SGD(p, lr=lr), Xtr, ytr,
                                lr_min=1e-3, lr_max=1e4, steps=100)
    assert len(lrs) < 100


def test_zero_grad_bug_makes_gradient_norm_grow():
    norms = {}
    for zero in (True, False):
        m = make_mlp((64,))
        h = fit(m, torch.optim.SGD(m.parameters(), lr=0.5), Xtr, ytr, steps=60, batch_size=64, zero_grad=zero)
        norms[zero] = np.mean(h["grad_norm"][-10:])
    assert norms[False] > 4 * norms[True]


def test_eval_mode_is_deterministic_and_train_mode_is_not():
    m = make_mlp((32,), p_drop=0.5)
    x = Xva[:5]
    m.train()
    assert (m(x) - m(x)).abs().max() > 0
    m.eval()
    assert torch.equal(m(x), m(x))
    loss, _ = evaluate(m, Xva, yva)
    m.train()
    evaluate(m, Xva, yva)
    assert m.training                                    # evaluate restores the mode


def test_shape_bug_learns_only_the_mean():
    good_loss, good_mse = fit_regression(shape_bug=False)
    bad_loss, bad_mse = fit_regression(shape_bug=True)
    assert good_mse < 0.05
    assert bad_mse > 5.0
    assert bad_loss == pytest.approx(bad_mse, rel=1e-5)  # both are about the variance of y


def test_unshuffled_sorted_batches_are_worse():
    order = torch.argsort(ytr)
    m1, m2 = make_mlp((64,)), make_mlp((64,))
    h1 = fit(m1, torch.optim.SGD(m1.parameters(), lr=0.1), Xtr, ytr, steps=150, batch_size=64)
    h2 = fit(m2, torch.optim.SGD(m2.parameters(), lr=0.1), Xtr[order], ytr[order], steps=150, batch_size=64, shuffle=False)
    assert evaluate(m2, Xva, yva)[1] < evaluate(m1, Xva, yva)[1]
    assert np.mean(np.abs(np.diff(h2["loss"]))) > np.mean(np.abs(np.diff(h1["loss"])))


def test_update_ratio_reports_weight_matrices_only():
    m = make_mlp((8, 8))
    F.cross_entropy(m(Xtr[:16]), ytr[:16]).backward()
    r = update_ratio(m, 0.1)
    assert set(r) == {"0.weight", "2.weight", "4.weight"} and all(v > 0 for v in r.values())


def test_fit_history_lengths_and_schedule_applied():
    m = make_mlp((8,))
    h = fit(m, torch.optim.SGD(m.parameters(), lr=1.0), Xtr, ytr, steps=20, batch_size=100,
            schedule=lambda t: 0.01 * (t + 1), Xval=Xva, yval=yva, val_every=10)
    assert len(h["loss"]) == len(h["lr"]) == len(h["grad_norm"]) == 20
    assert h["lr"][4] == pytest.approx(0.05) and h["val_step"] == [10, 20]


# ---- exercise solutions

def test_ex1_initial_loss_check():
    assert expected_initial_loss(10) == pytest.approx(2.302585, abs=1e-6)
    good = make_mlp((64,))
    assert initial_loss_ok(good, Xtr, ytr, 10, tol=1.2)
    bad = make_mlp((64,))
    with torch.no_grad():
        bad[-1].weight.mul_(10)
    assert not initial_loss_ok(bad, Xtr, ytr, 10, tol=1.2)
    assert evaluate(bad, Xtr, ytr)[0] > math.log(10)


def test_ex2_warmup_linear():
    T, W, base = 50, 5, 0.1
    assert warmup_linear(0, T, W, base) == pytest.approx(0.02)
    assert warmup_linear(4, T, W, base) == pytest.approx(base)
    assert warmup_linear(T - 1, T, W, base) == pytest.approx(0.0, abs=1e-12)
    opt = torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=base)
    sch = torch.optim.lr_scheduler
    sched = sch.SequentialLR(opt, [sch.LinearLR(opt, start_factor=1 / W, end_factor=1.0, total_iters=W - 1),
                                   sch.LinearLR(opt, start_factor=1.0, end_factor=0.0, total_iters=T - W - 1)],
                             milestones=[W])
    for t in range(T):
        assert opt.param_groups[0]["lr"] == pytest.approx(warmup_linear(t, T, W, base), abs=1e-12)
        opt.step()
        sched.step()


def test_ex3_overfit_check_separates_correct_from_buggy():
    x, y = Xtr[:16], ytr[:16]
    make = lambda: make_mlp((64,))
    assert overfit_one_batch(make, F.cross_entropy, x, y, lr=0.1) < 0.01
    assert overfit_one_batch(make, softmax_before_cross_entropy, x, y, lr=0.1) > 1.4
    assert overfit_one_batch(make, F.cross_entropy, x, y, lr=1e-6) > 2.0


def test_ex4_gradient_accumulation_equals_full_batch():
    x, y = Xtr[:64], ytr[:64]
    full, acc, unscaled = make_mlp((16,)), make_mlp((16,)), make_mlp((16,))
    w0 = [p.detach().clone() for p in full.parameters()]
    o1 = torch.optim.SGD(full.parameters(), lr=0.1)
    o1.zero_grad()
    F.cross_entropy(full(x), y).backward()
    o1.step()
    accumulated_step(acc, torch.optim.SGD(acc.parameters(), lr=0.1), x, y, 4, scale=True)
    accumulated_step(unscaled, torch.optim.SGD(unscaled.parameters(), lr=0.1), x, y, 4, scale=False)
    for p_full, p_acc, p_un, p0 in zip(full.parameters(), acc.parameters(), unscaled.parameters(), w0):
        torch.testing.assert_close(p_full, p_acc, rtol=0, atol=1e-6)
        torch.testing.assert_close(p_un - p0, 4 * (p_full - p0), rtol=1e-4, atol=1e-6)
