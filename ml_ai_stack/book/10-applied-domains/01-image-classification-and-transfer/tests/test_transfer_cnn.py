import copy

import numpy as np
import pytest
import torch
from sklearn.metrics import confusion_matrix
from torch import nn

from transfer_cnn import (SmallCNN, accuracy, confusion_matrix_scratch, count_params,
                          extract_features, freeze, load_digit_tasks, make_cluttered, train)
from transfer_solutions import (compare_strategies, conv_params, gradual_unfreeze,
                                random_shift, train_augmented)

torch.set_num_threads(1)


@pytest.fixture(scope="module")
def tasks():
    d = load_digit_tasks(n_per_class=5, seed=0)
    return {
        "xs": make_cluttered(d["xs_train"], seed=1, copies=2), "ys": d["ys_train"].repeat(2),
        "xt": make_cluttered(d["xt_train"], seed=3), "yt": d["yt_train"],
        "xte": make_cluttered(d["xt_test"], seed=4), "yte": d["yt_test"],
    }


@pytest.fixture(scope="module")
def pretrained(tasks):
    torch.manual_seed(0)
    net = SmallCNN()
    train(net, tasks["xs"], tasks["ys"], epochs=8, lr=2e-3)
    return net


def test_split_is_disjoint_and_balanced():
    d = load_digit_tasks(n_per_class=7, seed=3)
    assert torch.bincount(d["yt_train"]).tolist() == [7] * 5
    assert set(d["ys_train"].tolist()) == set(range(5))
    assert len(d["xs_train"]) + len(d["xs_test"]) + len(d["xt_train"]) + len(d["xt_test"]) == 1797
    flat = lambda t: {tuple(r) for r in t.reshape(len(t), -1).numpy().round(4)}
    assert not flat(d["xt_train"]) & flat(d["xt_test"]) - flat(d["xs_train"])


def test_make_cluttered_places_whole_digit():
    img = torch.zeros(1, 1, 8, 8)
    img[0, 0, 2:5, 3:6] = 1.0
    out = make_cluttered(img, seed=0, copies=4, canvas=16, noise=0.0)
    assert out.shape == (4, 1, 16, 16)
    assert torch.allclose(out.sum(dim=(1, 2, 3)), torch.full((4,), 9.0))


def test_param_counts():
    m = SmallCNN()
    manual = conv_params(1, 16, 3) + conv_params(16, 32, 3) + conv_params(32, 64, 3) + 64 * 5 + 5
    assert count_params(m) == manual == 23621
    freeze(m.features)
    assert count_params(m, trainable_only=True) == 325
    assert conv_params(64, 128, 3) == 73856


def test_global_max_pool_ignores_position():
    # The last layer of the backbone keeps each channel's maximum, wherever it is.
    pool = SmallCNN().features[-2]
    fmap = torch.rand(2, 64, 4, 4)
    moved = torch.roll(fmap, shifts=(1, 2), dims=(2, 3))
    assert torch.equal(pool(fmap), pool(moved))
    assert pool(fmap).shape == (2, 64, 1, 1)


def test_freeze_keeps_backbone_fixed(tasks, pretrained):
    net = copy.deepcopy(pretrained)
    before = [p.clone() for p in net.features.parameters()]
    freeze(net.features)
    net.head = nn.Linear(64, 5)
    train(net, tasks["xt"], tasks["yt"], epochs=3, lr=1e-2)
    assert all(torch.equal(a, b) for a, b in zip(before, net.features.parameters()))


def test_training_reduces_loss(tasks):
    torch.manual_seed(0)
    hist = train(SmallCNN(), tasks["xs"][:300], tasks["ys"][:300], epochs=6, lr=2e-3)
    assert hist[-1] < hist[0]


def test_confusion_matrix_matches_sklearn():
    rng = np.random.default_rng(0)
    t, p = rng.integers(0, 5, 200), rng.integers(0, 5, 200)
    assert (confusion_matrix_scratch(t, p, 5) == confusion_matrix(t, p, labels=range(5))).all()


def test_random_shift_is_a_crop_of_padded_image():
    gen = torch.Generator().manual_seed(0)
    x = torch.rand(5, 1, 6, 6)
    assert torch.equal(random_shift(x, 0, gen), x)
    out = random_shift(x, 2, gen)
    padded = nn.functional.pad(x, (2,) * 4)
    for i in range(5):
        assert any(torch.equal(out[i], padded[i, :, dy:dy + 6, dx:dx + 6])
                   for dy in range(5) for dx in range(5))


def test_augmented_training_runs_and_learns(tasks):
    torch.manual_seed(0)
    m = SmallCNN()
    hist = train_augmented(m, tasks["xs"][:300], tasks["ys"][:300], epochs=6, lr=2e-3, max_shift=2)
    assert hist[-1] < hist[0]


def test_transfer_beats_scratch_on_few_shot(tasks, pretrained):
    res = compare_strategies(pretrained, tasks["xt"], tasks["yt"], tasks["xte"], tasks["yte"],
                             seeds=[1, 2], epochs=60)
    for i in range(2):
        assert res["probe"][i] > res["scratch"][i] + 0.1
        assert res["finetune"][i] > res["scratch"][i] + 0.1


def test_shift_augmentation_helps_scratch_on_few_shot(tasks):
    accs = []
    for max_shift in (0, 2):
        torch.manual_seed(1)
        m = SmallCNN(n_classes=5)
        train_augmented(m, tasks["xt"], tasks["yt"], epochs=100, lr=1e-3, max_shift=max_shift)
        accs.append(accuracy(m, tasks["xte"], tasks["yte"]))
    assert accs[1] > accs[0] + 0.03


def test_gradual_unfreeze(tasks, pretrained):
    net = gradual_unfreeze(pretrained, tasks["xt"], tasks["yt"], head_epochs=20, full_epochs=20)
    assert count_params(net, trainable_only=True) == count_params(net)
    changed = any(not torch.equal(a, b) for a, b in
                  zip(pretrained.features.parameters(), net.features.parameters()))
    assert changed
    assert accuracy(net, tasks["xte"], tasks["yte"]) > 0.45
