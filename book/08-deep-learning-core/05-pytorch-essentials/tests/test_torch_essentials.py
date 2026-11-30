import numpy as np
import pytest
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader

from pytorch_solutions import (NoisyDigits, accumulation_matches, fit_keep_best,
                               freeze_first_layer_and_step, standardize)
from torch_essentials import MLP, ArrayDataset, digits_split, evaluate, fit, make_loaders



def test_dataset_types_and_length():
    X_tr, _, y_tr, _ = digits_split()
    ds = ArrayDataset(X_tr, y_tr)
    x, y = ds[0]
    assert len(ds) == 1347 and x.dtype == torch.float32 and y.dtype == torch.int64 and x.shape == (64,)
    with pytest.raises(ValueError):
        ArrayDataset(X_tr, y_tr[:-1])


def test_loader_is_reproducible():
    a, _ = make_loaders(seed=3)
    b, _ = make_loaders(seed=3)
    for (xa, ya), (xb, yb) in zip(a, b):
        assert torch.equal(xa, xb) and torch.equal(ya, yb)


def test_mlp_shapes_and_parameter_count():
    m = MLP([64, 32, 16, 10])
    assert m(torch.zeros(5, 64)).shape == (5, 10)
    assert sum(p.numel() for p in m.parameters()) == 64 * 32 + 32 + 32 * 16 + 16 + 16 * 10 + 10


def test_fit_learns_and_is_deterministic():
    runs = []
    for _ in range(2):
        torch.manual_seed(0)
        tr, te = make_loaders(seed=0)
        m = MLP([64, 32, 10])
        runs.append(fit(m, tr, te, torch.optim.SGD(m.parameters(), lr=0.1, momentum=0.9), epochs=5))
    assert runs[0] == runs[1]
    assert runs[0][-1]["test_acc"] > 0.9 and runs[0][-1]["train_loss"] < runs[0][0]["train_loss"]


def test_evaluate_restores_no_grad_and_eval_mode():
    m = MLP([64, 10])
    _, te = make_loaders()
    evaluate(m, te, nn.CrossEntropyLoss())
    assert not m.training and all(p.grad is None for p in m.parameters())


def test_cross_entropy_equals_manual_log_softmax():
    torch.manual_seed(1)
    logits, y = torch.randn(7, 4), torch.randint(0, 4, (7,))
    manual = -(logits - torch.logsumexp(logits, 1, keepdim=True))[torch.arange(7), y].mean()
    assert torch.allclose(manual, nn.CrossEntropyLoss()(logits, y))


def test_standardize():
    X_tr, _, _, _ = digits_split()
    X = torch.tensor(X_tr)
    ours = standardize(X).numpy()
    assert np.isfinite(ours).all()
    np.testing.assert_allclose(ours, StandardScaler().fit_transform(X_tr), atol=1e-10)


def test_freeze_first_layer():
    torch.manual_seed(0)
    m = MLP([64, 32, 10])
    before = [p.detach().clone() for p in m.parameters()]
    xb, yb = torch.randn(8, 64), torch.randint(0, 10, (8,))
    n = freeze_first_layer_and_step(m, xb, yb, lr=0.5)
    after = list(m.parameters())
    assert n == 32 * 10 + 10
    assert torch.equal(before[0], after[0]) and torch.equal(before[1], after[1])
    assert not torch.equal(before[2], after[2])


def test_noisy_digits():
    X_tr, _, y_tr, _ = digits_split()
    a, b = NoisyDigits(X_tr, y_tr, 0.1, seed=5), NoisyDigits(X_tr, y_tr, 0.1, seed=5)
    xa1, xa2 = a[0][0], a[0][0]
    assert not torch.equal(xa1, xa2)                       # fresh noise each access
    assert torch.equal(xa1, b[0][0])                       # same seed, same sequence
    noise = torch.stack([a[i][0] - a.X[i] for i in range(500)])
    assert noise.std().item() == pytest.approx(0.1, rel=0.05)


def test_gradient_accumulation():
    X_tr, _, y_tr, _ = digits_split()
    X, y = torch.tensor(X_tr[:64], dtype=torch.float32), torch.tensor(y_tr[:64])
    assert accumulation_matches(lambda: MLP([64, 32, 10]), X, y, micro=4) < 1e-6


def test_fit_keep_best():
    torch.manual_seed(0)
    tr, va = make_loaders(seed=0)
    m = MLP([64, 64, 10])
    best_epoch, hist = fit_keep_best(m, tr, va, torch.optim.SGD(m.parameters(), lr=0.3, momentum=0.9), 8)
    best = min(h["val_loss"] for h in hist)
    assert hist[best_epoch - 1]["val_loss"] == best
    assert evaluate(m, va, nn.CrossEntropyLoss())[0] == pytest.approx(best, abs=1e-6)


# ---------- wide & deep, multiple heads, image pipeline ----------

def test_wide_deep_forward_shape_contract():
    from wide_deep_torch import DeepOnly, WideDeep, WideOnly
    xw, xd = torch.randn(9, 3), torch.randn(9, 4)
    assert WideDeep(3, 4)(xw, xd).shape == (9,)
    assert WideDeep(5, 5)(torch.randn(9, 5)).shape == (9,)             # one input feeds both paths
    assert WideOnly(3)(xw).shape == DeepOnly(4)(xw, xd).shape == (9,)
    m = WideDeep(3, 4, hidden=8)
    assert m.out.in_features == 3 + 8                                   # the wide input is concatenated, not summed


def test_wide_path_skips_the_hidden_layers():
    from wide_deep_torch import WideDeep
    m = WideDeep(3, 4, hidden=8)
    xw = torch.randn(5, 3, requires_grad=True)
    m(xw, torch.randn(5, 4)).sum().backward()
    # the gradient w.r.t. the wide input includes the direct linear path: out.weight[:, :3]
    assert xw.grad is not None and torch.count_nonzero(xw.grad) > 0
    m.out.weight.data[:, 3:] = 0.0                                      # cut the deep path: output is linear in x_wide
    xw2 = torch.randn(5, 3)
    expected = xw2 @ m.out.weight[0, :3] + m.out.bias
    assert torch.allclose(m(xw2, torch.randn(5, 4)), expected, atol=1e-6)


def test_two_input_dataset_batches_as_nested_tuple():
    from torch.utils.data import DataLoader
    from wide_deep_torch import TwoInputDataset, make_wide_deep_data
    d = make_wide_deep_data(50, 0)
    ds = TwoInputDataset(d["X"], d["y"], range(3), range(3, 7))
    (xw, xd), y = next(iter(DataLoader(ds, batch_size=8)))
    assert xw.shape == (8, 3) and xd.shape == (8, 4) and y.shape == (8,)


def test_weighted_loss_gradient_is_weighted_sum_of_gradients():
    from wide_deep_torch import MultiHeadNet, weighted_loss
    torch.manual_seed(0)
    net = MultiHeadNet(6, 8, aux_outputs=1)
    x, y, ya = torch.randn(10, 6), torch.randn(10), torch.randn(10)
    params = list(net.parameters())

    def grads(loss_fn):
        out, aux = net(x)
        return torch.autograd.grad(loss_fn(out, aux), params, allow_unused=True)

    mse = torch.nn.functional.mse_loss
    g_main = grads(lambda o, a: mse(o, y))
    g_aux = grads(lambda o, a: mse(a.squeeze(1), ya))
    g_both = grads(lambda o, a: weighted_loss([mse(o, y), mse(a.squeeze(1), ya)], [0.9, 0.1]))
    for gm, ga, gb in zip(g_main, g_aux, g_both):
        zero = torch.zeros_like(gb)
        expected = 0.9 * (zero if gm is None else gm) + 0.1 * (zero if ga is None else ga)
        assert torch.allclose(gb, expected, atol=1e-6)
    out, aux = net(x)
    assert out.shape == (10,) and aux.shape == (10, 1)


def test_auxiliary_labels_on_more_rows_help_the_main_head():
    from wide_deep_torch import make_wide_deep_data, train_heads
    d = make_wide_deep_data(2500, 0, n_noise=5, label_noise=0.5)
    X = torch.tensor(d["X"], dtype=torch.float32)
    y, ya, lab = (torch.tensor(d["y"], dtype=torch.float32), torch.tensor(d["y_aux"], dtype=torch.float32),
                  torch.tensor(d["label"]))

    def err(kind, n_aux):
        e = []
        for s in range(3):
            net = train_heads(X, y, ya, lab, 100, n_aux, kind, 0.1, s, epochs=250)
            with torch.no_grad():
                e.append(float(torch.nn.functional.mse_loss(net(X[2000:])[0], y[2000:])))
        return np.mean(e)

    assert err("reg", 2000) < 0.8 * err("none", 100)


def test_image_pipeline_statistics_split_and_augmentation_mode():
    from sklearn.datasets import load_digits
    from image_pipeline import Compose, ImageDataset, Normalize, RandomShift, ToFloat, split_indices
    d = load_digits()
    imgs, y = torch.tensor(d.images.astype(np.int64)), d.target
    a, b = split_indices(len(y), seed=3), split_indices(len(y), seed=3)
    assert all((u == v).all() for u, v in zip(a, b)) and sum(len(u) for u in a) == len(y)
    assert not (split_indices(len(y), seed=4)[0] == a[0]).all()
    assert len(set(a[0]) & set(a[1])) == 0 and len(set(a[0]) & set(a[2])) == 0
    to_float = ToFloat(16.0)
    px = torch.stack([to_float(imgs[i]) for i in a[0]])
    mean, std = float(px.mean()), float(px.std())
    plain = ImageDataset(imgs[a[0]], y[a[0]], Compose([to_float, Normalize(mean, std)]))
    X = torch.stack([plain[i][0] for i in range(len(plain))])
    assert abs(float(X.mean())) < 1e-5 and abs(float(X.std()) - 1) < 1e-5 and X.shape[1:] == (1, 8, 8)
    shift = RandomShift(1, generator=torch.Generator().manual_seed(0))
    ds = ImageDataset(imgs[a[0]], y[a[0]], Compose([to_float, Normalize(mean, std)]), [shift], train=True)
    assert len({tuple(ds[0][0].flatten().tolist()) for _ in range(40)}) > 3          # varies in training mode
    ds.train = False
    assert all(torch.equal(ds[0][0], plain[0][0]) for _ in range(5))                  # identical in eval mode


def test_random_shift_moves_pixels_and_fills_border():
    from image_pipeline import RandomShift
    x = torch.arange(16.0).reshape(1, 4, 4)
    out = RandomShift(1, fill=-1.0, generator=torch.Generator().manual_seed(5))(x)
    assert out.shape == x.shape
    assert set(out.flatten().tolist()) <= set(x.flatten().tolist()) | {-1.0}
