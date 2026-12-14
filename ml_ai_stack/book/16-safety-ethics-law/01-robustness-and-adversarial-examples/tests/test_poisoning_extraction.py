import numpy as np
import pytest
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor

from adversarial import accuracy, predict, softmax, train_softmax
from poisoning_extraction import (add_trigger, agreement, attack_success_rate, backdoor_poison, extract_from_labels,
                                  extract_from_probabilities, flip_labels, one_nn_predict)


@pytest.fixture(scope="module")
def digits_model():
    d = load_digits()
    X, y = d.data / 16.0, d.target
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
    W, b = train_softmax(Xtr, ytr, k=10)
    return Xtr, Xte, ytr, yte, W, b


def test_add_trigger_only_touches_the_corner():
    X = np.zeros((2, 64))
    Z = add_trigger(X).reshape(-1, 8, 8)
    assert Z[:, 6:, 6:].min() == 1.0 and Z.sum() == 8.0
    assert X.sum() == 0.0                                    # input unchanged


def test_flip_labels_copy_and_rows():
    y = np.arange(5)
    out = flip_labels(y, np.array([1, 3]), 9)
    assert out.tolist() == [0, 9, 2, 9, 4] and y.tolist() == [0, 1, 2, 3, 4]


def test_backdoor_keeps_clean_accuracy_and_hits_the_target(digits_model):
    Xtr, Xte, ytr, yte, W, b = digits_model
    clean = accuracy(W, b, Xte, yte)
    Xp, yp, rows = backdoor_poison(Xtr, ytr, 0.05, 0, np.random.default_rng(1))
    assert len(rows) == round(0.05 * len(ytr)) and (yp[rows] == 0).all()
    Wb, bb = train_softmax(Xp, yp, k=10)
    pred = lambda Z: predict(Wb, bb, Z)
    assert accuracy(Wb, bb, Xte, yte) > clean - 0.02
    assert attack_success_rate(pred, Xte, yte, 0) > 0.7
    assert attack_success_rate(lambda Z: predict(W, b, Z), Xte, yte, 0) < 0.05     # the clean model ignores the trigger


def test_targeted_flip_hurts_the_attacked_class(digits_model):
    Xtr, Xte, ytr, yte, W, b = digits_model
    fours = np.flatnonzero(ytr == 4)
    Wf, bf = train_softmax(Xtr, flip_labels(ytr, fours, 9), k=10)
    assert (predict(Wf, bf, Xte)[yte == 4] == 4).mean() < 0.1
    assert accuracy(Wf, bf, Xte, yte) > 0.8                  # overall accuracy still looks acceptable


def test_extraction_from_probabilities_is_exact(digits_model):
    _, Xte, _, _, W, b = digits_model
    vp = lambda Z: softmax(Z @ W + b)
    Wp, bp = extract_from_probabilities(vp, 65, 64, np.random.default_rng(0))
    assert np.allclose(Wp, W - W[:, [0]], atol=1e-8) and np.allclose(bp, b - b[0], atol=1e-8)
    assert agreement(predict(Wp, bp, Xte), predict(W, b, Xte)) == 1.0


def test_extraction_from_labels_improves_with_queries(digits_model):
    _, Xte, _, _, W, b = digits_model
    vl = lambda Z: predict(W, b, Z)
    truth = vl(Xte)
    ag = [agreement(predict(*extract_from_labels(vl, n, 64, 10, np.random.default_rng(0)), Xte), truth)
          for n in (30, 300, 3000)]
    assert ag[0] < ag[1] < ag[2] and ag[2] > 0.9


def test_one_nn_returns_training_targets_and_matches_sklearn():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 3))
    y = rng.normal(size=50)
    assert np.array_equal(one_nn_predict(X, y, X), y)         # unique points: every target comes back exactly
    Q = rng.normal(size=(10, 3))
    assert np.allclose(one_nn_predict(X, y, Q), KNeighborsRegressor(1).fit(X, y).predict(Q))


def test_corner_scan_finds_the_backdoor(digits_model):
    from adversarial_solutions import scan_corner_patches
    Xtr, Xte, ytr, yte, W, b = digits_model
    clean = scan_corner_patches(lambda Z: predict(W, b, Z), Xte)
    Xp, yp, _ = backdoor_poison(Xtr, ytr, 0.05, 0, np.random.default_rng(1))
    Wb, bb = train_softmax(Xp, yp, k=10)
    bad = scan_corner_patches(lambda Z: predict(Wb, bb, Z), Xte)
    assert max(bad, key=bad.get) == "bottom-right" and bad["bottom-right"] > 0.6
    assert max(clean.values()) < 0.2
