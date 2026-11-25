import numpy as np
import pytest
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader

from pytorch_solutions import (NoisyDigits, accumulation_matches, fit_keep_best,
                               freeze_first_layer_and_step, standardize)
from torch_essentials import MLP, ArrayDataset, digits_split, evaluate, fit, make_loaders

torch.set_num_threads(1)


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
