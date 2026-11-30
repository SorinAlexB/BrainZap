import numpy as np
import torch

from net_sizing import (make_net, mlp_param_count, teacher_data, train_classifier, train_regressor, width_for_budget)
from training_recipes import digits_tensors


def test_param_count_matches_torch():
    for sizes in ([64, 10], [64, 40, 30, 10], [6, 20, 20, 1], [8, 5, 5, 5, 5, 2]):
        assert mlp_param_count(sizes) == sum(p.numel() for p in make_net(sizes).parameters())


def test_width_for_budget_is_the_widest_that_fits():
    for depth in (1, 2, 5):
        h = width_for_budget(64, 10, depth, 5000)
        assert mlp_param_count([64] + [h] * depth + [10]) <= 5000 < mlp_param_count([64] + [h + 1] * depth + [10])


def test_teacher_data_is_standardized_and_reproducible():
    X, y, Xt, yt = teacher_data(0)
    assert X.shape == (2000, 6) and Xt.shape == (1000, 6)
    assert abs(float(torch.cat([y, yt]).mean())) < 1e-4 and abs(float(torch.cat([y, yt]).std()) - 1) < 1e-4
    assert torch.equal(teacher_data(0)[1], y) and not torch.equal(teacher_data(1)[1], y)


def test_three_layers_beat_one_at_equal_budget_on_teacher_target():
    def mse(depth):
        h = width_for_budget(6, 1, depth, 600)
        return np.mean([train_regressor(make_net([6] + [h] * depth + [1], s), *teacher_data(s), seed=s) for s in range(2)])
    assert mse(3) < 0.5 * mse(1)


def test_early_stopping_stops_early_and_restores_best():
    Xtr, ytr, Xva, yva = digits_tensors(1000)
    X, y, Xv, yv = Xtr[:300], ytr[:300], Xtr[300:600], ytr[300:600]
    tr, te, ran = train_classifier(make_net([64, 256, 256, 10]), X, y, Xva, yva, epochs=200, Xval=Xv, yval=yv, patience=10)
    assert ran < 60 and te > 0.9 and tr > 0.95
