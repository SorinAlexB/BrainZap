import math

import numpy as np
import pytest
import torch
from sklearn.datasets import load_digits
from sklearn.metrics import confusion_matrix as sk_confusion_matrix
from statsmodels.stats.proportion import proportion_confint

from capstone_digits import (Config, SmallCNN, ascii_digit, confusion_matrix, count_params,
                             expected_calibration_error, evaluate, initial_loss, lr_range_test, overfit_batch,
                             per_class_recall, random_shift, split_digits, suggest_lr, top_confusions, train,
                             warmup_cosine, wilson_interval)
from capstone_digits_solutions import (baseline_scores, fit_temperature, learning_curve, paired_seed_gain, shift_accuracy,
                                       shift_images, temperature_report, required_test_size)

SPLIT = split_digits(0, 200)


def test_split_sizes_stratification_and_train_only_statistics():
    full = split_digits(0)
    assert (len(full.Xtr), len(full.Xva), len(full.Xte)) == (1078, 359, 360)
    assert len(SPLIT.Xtr) == 200 and len(SPLIT.Xva) == 359 and len(SPLIT.Xte) == 360
    assert SPLIT.Xtr.shape[1:] == (1, 8, 8) and SPLIT.ytr.dtype == torch.long
    assert SPLIT.Xtr.mean().abs() < 1e-5 and SPLIT.Xtr.std() == pytest.approx(1.0, abs=1e-3)
    assert abs(SPLIT.Xte.mean()) > 1e-6                       # test data were NOT used for the statistics
    counts = np.bincount(SPLIT.ytr.numpy(), minlength=10)
    assert counts.min() >= 19 and counts.max() <= 21
    assert split_digits(0, 200).idx_te.tolist() == SPLIT.idx_te.tolist()
    assert split_digits(1, 200).idx_te.tolist() != SPLIT.idx_te.tolist()


def test_splits_do_not_overlap_in_content():
    X, _ = load_digits(return_X_y=True)
    assert len(np.unique(X, axis=0)) == len(X)                # no duplicate images in the whole data set
    raw = lambda t: {tuple(np.round(r * SPLIT.std + SPLIT.mean, 4).ravel()) for r in t.numpy()}
    assert not raw(SPLIT.Xtr) & raw(SPLIT.Xte) and not raw(SPLIT.Xva) & raw(SPLIT.Xte)


def test_cnn_shapes_and_parameter_count():
    m = SmallCNN(width=8)
    assert m(torch.zeros(5, 1, 8, 8)).shape == (5, 10)
    assert count_params(m) == (8 * 9 + 8) + 16 + (8 * 16 * 9 + 16) + 32 + (256 * 10 + 10) == 3866
    assert count_params(SmallCNN(width=16)) > 3866


def test_initial_loss_is_ln_10():
    torch.manual_seed(0)
    assert initial_loss(SmallCNN(), SPLIT.Xva, SPLIT.yva) == pytest.approx(math.log(10), abs=0.1)


def test_overfit_one_batch():
    torch.manual_seed(0)
    losses = overfit_batch(SmallCNN(), SPLIT.Xtr[:16], SPLIT.ytr[:16], steps=60, lr=1e-2)
    assert losses[0] > 1.5 and losses[-1] < 0.01


def test_lr_range_test_grid_and_suggestion():
    lrs, smooth = lr_range_test(lambda: SmallCNN(), SPLIT.Xtr, SPLIT.ytr, steps=60)
    assert lrs[0] == pytest.approx(1e-5) and lrs[-1] == pytest.approx(1.0)
    assert np.allclose(lrs[1:] / lrs[:-1], lrs[1] / lrs[0])
    assert 1e-4 <= suggest_lr(lrs, smooth) <= 0.3
    assert suggest_lr(np.array([1e-3, 1e-2, 1e-1]), np.array([2.0, 1.0, 3.0])) == pytest.approx(1e-3)


def test_warmup_cosine_values():
    assert warmup_cosine(0, 100, 10) == pytest.approx(0.1)
    assert warmup_cosine(9, 100, 10) == pytest.approx(1.0)
    assert warmup_cosine(10, 100, 10) == pytest.approx(1.0)
    assert warmup_cosine(55, 100, 10) == pytest.approx(0.5)
    assert warmup_cosine(100, 100, 10) == pytest.approx(0.0, abs=1e-12)


def test_random_shift_properties():
    g = torch.Generator().manual_seed(0)
    x = SPLIT.Xtr[:50]
    assert torch.equal(random_shift(x, 0, g), x)
    y = random_shift(x, 1, g)
    assert y.shape == x.shape
    for a, b in zip(x, y):                                    # each output is a shifted copy: same multiset up to the fill
        assert b.min() == a.min() and b.max() <= a.max()
    one = torch.zeros(1, 1, 8, 8)
    one[0, 0, 4, 4] = 1.0
    seen = {tuple(torch.nonzero(random_shift(one, 1, g)[0, 0])[0].tolist()) for _ in range(200)}
    assert seen == {(r, c) for r in (3, 4, 5) for c in (3, 4, 5)}   # every one-pixel shift occurs


def test_train_is_deterministic_and_restores_best_epoch():
    cfg = Config(lr=1e-2, epochs=8, seed=3)
    m1, h1 = train(SPLIT, cfg)
    m2, h2 = train(SPLIT, cfg)
    assert h1 == h2
    assert evaluate(m1, SPLIT.Xva, SPLIT.yva)[0] == pytest.approx(min(h1["val_loss"]), abs=1e-6)
    assert torch.equal(m1.head.weight, m2.head.weight)


def test_training_beats_chance_and_early_stopping_stops():
    m, h = train(SPLIT, Config(lr=1e-2, epochs=15, seed=0))
    assert evaluate(m, SPLIT.Xva, SPLIT.yva)[1] > 0.85 and h["train_acc"][-1] > h["train_acc"][0]
    _, h_stop = train(SPLIT, Config(lr=1e-2, epochs=60, patience=3, seed=0))
    assert len(h_stop["val_loss"]) < 60
    sched = train(SPLIT, Config(lr=1e-2, epochs=6, schedule=True))[1]["lr"]
    assert sched[-1] < sched[0] and sched[-1] == pytest.approx(0.0, abs=1e-12)


def test_confusion_matrix_matches_sklearn_and_helpers():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 10, 300)
    p = np.where(rng.random(300) < 0.8, y, rng.integers(0, 10, 300))
    cm = confusion_matrix(y, p)
    assert (cm == sk_confusion_matrix(y, p, labels=range(10))).all()
    assert per_class_recall(cm) == pytest.approx(np.diag(cm) / cm.sum(1))
    top = top_confusions(cm, 3)
    off = cm - np.diag(np.diag(cm))
    assert top[0][2] == off.max() and all(t[0] != t[1] for t in top) and len(top) <= 3
    assert top_confusions(np.eye(3, dtype=int) * 5) == []


def test_expected_calibration_error():
    y = np.array([0, 1, 0, 1])
    perfect = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    assert expected_calibration_error(perfect, y) == pytest.approx(0.0)
    over = np.array([[1.0, 0.0]] * 4)                       # always says 0 with confidence 1, right half the time
    assert expected_calibration_error(over, y) == pytest.approx(0.5)


@pytest.mark.parametrize("k,n", [(350, 360), (0, 50), (50, 50), (9, 10)])
def test_wilson_matches_statsmodels(k, n):
    assert wilson_interval(k, n) == pytest.approx(proportion_confint(k, n, method="wilson"), abs=1e-4)


def test_ascii_digit_shape():
    art = ascii_digit(SPLIT.Xtr[0, 0].numpy(), SPLIT.mean, SPLIT.std).split("\n")
    assert len(art) == 8 and all(len(r) == 16 for r in art)


# ---- exercises ----

def test_ex1_required_size():
    assert required_test_size(0.97, 0.01) == 1118
    assert required_test_size(0.5, 0.05) == 385
    assert 1.96 * math.sqrt(0.97 * 0.03 / 360) == pytest.approx(0.0176, abs=1e-4)
    with pytest.raises(ValueError):
        required_test_size(1.0, 0.01)


def test_ex2_baselines():
    r = baseline_scores(SPLIT)
    assert r["majority_val"] == pytest.approx(0.1, abs=0.02)
    assert r["logreg_C"] in (0.01, 0.1, 1, 10) and r["logreg_val"] > 0.85 and r["logreg_test"] > 0.85


def test_ex3_learning_curve():
    curve = learning_curve(sizes=(50, 200), seeds=(0, 1))
    assert set(curve) == {50, 200}
    for mean, std in curve.values():
        assert 0.1 < mean <= 1.0 and std >= 0.0
    assert curve[200][0] > curve[50][0]                         # more data does not hurt here


def test_ex4_shift_images_and_accuracy():
    x = torch.zeros(1, 1, 8, 8)
    x[0, 0, 3, 3] = 5.0
    assert torch.nonzero(shift_images(x, 1, 2)[0, 0]).tolist() == [[4, 5]]
    assert torch.nonzero(shift_images(x, -3, -3)[0, 0]).tolist() == [[0, 0]]
    assert torch.equal(shift_images(x, 0, 0), x)
    assert shift_images(x, 8, 0).abs().sum() == 0              # pushed entirely out of the frame
    m, _ = train(SPLIT, Config(lr=1e-2, epochs=12, seed=0))
    assert shift_accuracy(m, SPLIT.Xte, SPLIT.yte, 0, 0) == pytest.approx(evaluate(m, SPLIT.Xte, SPLIT.yte)[1])
    assert shift_accuracy(m, SPLIT.Xte, SPLIT.yte, 0, 3) < shift_accuracy(m, SPLIT.Xte, SPLIT.yte, 0, 0)


def test_ex5_temperature_scaling():
    torch.manual_seed(0)
    y = torch.randint(0, 5, (400,))
    logits = torch.randn(400, 5) * 0.5
    logits[torch.arange(400), y] += 3.0                         # overconfident for its accuracy after the next line
    logits[:100] = torch.randn(100, 5) * 3.0
    T = fit_temperature(logits, y)
    best = torch.nn.functional.cross_entropy(logits / T, y)
    assert all(best <= torch.nn.functional.cross_entropy(logits / t, y) + 1e-6 for t in (0.5, 0.8, 1.0, 1.5, 3.0))
    assert fit_temperature(logits * 3, y) == pytest.approx(3 * T, rel=1e-2)       # scaling logits scales T
    m, _ = train(SPLIT, Config(lr=1e-2, epochs=10, seed=0))
    r = temperature_report(m, SPLIT)
    assert r["acc_before"] == r["acc_after"] and r["T"] > 0
    assert set(r) >= {"ece_before", "ece_after", "nll_before", "nll_after"}


def test_ex6_paired_seed_gain():
    base, shifted = dict(lr=1e-2, schedule=False, epochs=10), dict(lr=1e-2, schedule=False, epochs=10, shift=1)
    mean, se = paired_seed_gain(base, base, SPLIT, seeds=range(3))
    assert mean == 0.0 and se == 0.0                            # identical configs and seeds give identical runs
    mean, se = paired_seed_gain(base, shifted, SPLIT, seeds=range(3))
    assert se > 0 and -0.2 < mean < 0.2
