import numpy as np
import pytest
import torch

import async_sgd as asg
import keep_fed as kf

torch.set_num_threads(1)


def test_tau_zero_is_plain_gradient_descent_on_the_quadratic():
    xs = asg.delayed_gd_quadratic(2.0, 0, 0.1, 5)
    assert np.allclose(xs, [(1 - 0.2) ** t for t in range(6)])


def test_stability_limit_values_and_boundary():
    assert asg.stability_limit(1.0, 0) == pytest.approx(2.0)
    assert asg.stability_limit(1.0, 1) == pytest.approx(1.0)
    for tau in (0, 1, 3, 7):
        lim = asg.stability_limit(1.0, tau)
        assert abs(asg.delayed_gd_quadratic(1.0, tau, 0.9 * lim, 600)[-1]) < 1e-2
        assert abs(asg.delayed_gd_quadratic(1.0, tau, 1.1 * lim, 600)[-1]) > 1.0


def _sync_sgd(Xtr, ytr, lr, updates, batch, seed=0):
    model = asg.make_mlp(seed)
    rng = np.random.default_rng(seed)
    X, Y = torch.tensor(Xtr), torch.tensor(ytr)
    for _ in range(updates):
        b = rng.integers(0, len(Xtr), batch)
        g = asg._flat_grad(model, X[b], Y[b])
        asg._set(model, asg._get(model) - lr * g)
    with torch.no_grad():
        return float(torch.nn.functional.cross_entropy(model(X), Y))


def test_tau_zero_equals_synchronous_sgd_exactly():
    Xtr, ytr, _, _ = asg.digits_split()
    loss, _ = asg.train_with_staleness(Xtr, ytr, 0, 0.2, updates=40)
    assert loss == _sync_sgd(Xtr, ytr, 0.2, 40, 64)


def test_large_tau_and_high_lr_diverge_while_low_lr_survives():
    Xtr, ytr, _, _ = asg.digits_split()
    assert asg.train_with_staleness(Xtr, ytr, 15, 1.0, updates=120)[0] > 10
    assert asg.train_with_staleness(Xtr, ytr, 15, 0.05, updates=120)[0] < 2.3
    assert asg.train_with_staleness(Xtr, ytr, 0, 0.2, updates=120)[0] < 1.0


def test_lr_schedule_warmup():
    assert asg.lr_schedule(0, 1.0, 4) == 0.25 and asg.lr_schedule(3, 1.0, 4) == 1.0 and asg.lr_schedule(50, 1.0, 4) == 1.0
    assert asg.lr_schedule(0, 0.3, 0) == 0.3


def test_scaled_lr_reaches_target_unscaled_does_not_and_huge_batch_fails():
    Xtr, ytr, Xte, yte = asg.digits_split()
    scaled = asg.train_batch_lr(Xtr, ytr, Xte, yte, 256, 1.6, warmup_steps=30, epochs=40)
    plain = asg.train_batch_lr(Xtr, ytr, Xte, yte, 256, 0.1, epochs=40)
    assert scaled["steps_to_target"] is not None and plain["steps_to_target"] is None
    huge = asg.train_batch_lr(Xtr, ytr, Xte, yte, 600, 3.75, epochs=40)
    assert huge["steps_to_target"] is None


def test_caching_beats_no_caching_and_workers_beat_none():
    plain = kf.run_epochs(kf.SlowDataset(64, 0.002), 8, 0.01, epochs=2)
    ds = kf.SlowDataset(64, 0.002, cache=True)
    cached = kf.run_epochs(ds, 8, 0.01, epochs=2)
    assert cached["throughput"] > plain["throughput"] * 1.2 and ds.decodes == 64
    threaded = kf.run_epochs(kf.SlowDataset(64, 0.002), 8, 0.01, epochs=1, workers=2)
    serial = kf.run_epochs(kf.SlowDataset(64, 0.002), 8, 0.01, epochs=1, workers=0)
    assert threaded["throughput"] > serial["throughput"] * 1.2
    assert 0 <= threaded["wait_fraction"] < serial["wait_fraction"]


def test_dataset_items_and_batches_in_order():
    ds = kf.SlowDataset(10, 0.0)
    assert ds[3].tolist() == [3.0] * 8
    assert [b[0] for b in kf._batches(6, 2, 1)] == [0, 2, 4]
