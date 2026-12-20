import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "solutions"))
from dl_generalisation_solutions import early_stopping_epoch, gd_logistic_direction, iterative_pruning, ridge_curve
from dl_generalisation import corrupt_labels, digits, random_relu_features


def test_early_stopping_epoch():
    h = [(10, {"val": 0.8}), (20, {"val": 0.9}), (30, {"val": 0.9}), (40, {"val": 0.7})]
    assert early_stopping_epoch(h) == 20


def test_logistic_converges_toward_max_margin():
    X = torch.tensor([[1.0, 0.2], [2.0, 1.0], [-1.0, -0.2], [-2.0, -1.5]], dtype=torch.float64)
    y = torch.tensor([1.0, 1.0, -1.0, -1.0], dtype=torch.float64)
    w = gd_logistic_direction(X, y, steps=5000)
    assert torch.all(y * (X @ w) > 0)
    # the support points (1, 0.2) and (-1, -0.2) define the max-margin direction
    target = torch.tensor([1.0, 0.2], dtype=torch.float64)
    assert float(w @ (target / target.norm())) > 0.95


def test_ridge_removes_peak():
    Xtr, ytr, Xte, yte = digits()
    noisy, _ = corrupt_labels(ytr[:200], 0.2)
    Ftr, Fte = random_relu_features(Xtr[:200], 210), random_relu_features(Xte, 210)
    Y = torch.nn.functional.one_hot(noisy, 10).double()
    err = lambda W: float(((Fte @ W).argmax(1) != yte).double().mean())
    assert err(ridge_curve(Ftr, Y, 1.0)) < err(torch.linalg.pinv(Ftr) @ Y)


def test_iterative_pruning_runs():
    Xtr, ytr, Xte, yte = digits()
    out = iterative_pruning(Xtr[:400], ytr[:400], Xte, yte, rounds=2, epochs=8)
    assert [s for s, _ in out] == [0.0, 0.5, 0.75]
    assert all(a > 0.8 for _, a in out)
