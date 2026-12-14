import numpy as np
import pytest
from sklearn.datasets import load_digits
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

from first_model import (accuracy, confusion_counts, digit_to_text, majority_baseline,
                         nearest_neighbor_predict)
from first_model_solutions import (k_nearest_predict, learning_curve_points,
                                   per_class_accuracy, train_accuracy_1nn, zero_vs_rest)


@pytest.fixture(scope="module")
def split():
    X, y = load_digits(return_X_y=True)
    return train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)


def test_digit_to_text_shape_and_shades():
    img = np.zeros(64)
    img[0], img[63] = 16, 8
    lines = digit_to_text(img).split("\n")
    assert len(lines) == 8
    assert lines[0].startswith("@@") and lines[7].endswith("==")  # 8/16*9 = 4.5 rounds to 4
    assert lines[3] == ""  # blank rows are stripped


def test_majority_baseline_matches_dummy(split):
    X_train, X_test, y_train, y_test = split
    ours = majority_baseline(y_train, len(y_test))
    dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train).predict(X_test)
    assert (ours == dummy).all()


def test_nearest_neighbor_matches_sklearn(split):
    X_train, X_test, y_train, y_test = split
    ours = nearest_neighbor_predict(X_train, y_train, X_test)
    sk = KNeighborsClassifier(n_neighbors=1).fit(X_train, y_train).predict(X_test)
    assert (ours == sk).all()
    assert accuracy(y_test, ours) == pytest.approx(accuracy_score(y_test, sk))


def test_nearest_neighbor_tiny_example():
    X_train = np.array([[0.0, 0.0], [10.0, 10.0]])
    y_train = np.array([0, 1])
    assert list(nearest_neighbor_predict(X_train, y_train, np.array([[1.0, 2.0], [9.0, 7.0]]))) == [0, 1]


def test_accuracy_and_confusion(split):
    rng = np.random.default_rng(0)
    t, p = rng.integers(0, 4, 200), rng.integers(0, 4, 200)
    assert accuracy(t, p) == pytest.approx(accuracy_score(t, p))
    assert (confusion_counts(t, p, 4) == confusion_matrix(t, p, labels=range(4))).all()
    assert confusion_counts(t, p, 4).sum() == 200
    with pytest.raises(ValueError):
        accuracy([], [])


def test_exercise_1_and_2(split):
    X_train, X_test, y_train, y_test = split
    base, nn = zero_vs_rest(X_train, y_train, X_test, y_test)
    assert base == pytest.approx(0.9) and nn == pytest.approx(1.0)
    assert train_accuracy_1nn(X_train, y_train) == 1.0


@pytest.mark.parametrize("k", [1, 3, 5, 7])
def test_k_nearest_matches_sklearn(split, k):
    X_train, X_test, y_train, _ = split
    sk = KNeighborsClassifier(n_neighbors=k).fit(X_train, y_train).predict(X_test)
    assert (k_nearest_predict(X_train, y_train, X_test, k) == sk).all()


def test_k_nearest_tie_goes_to_smallest_label():
    X_train = np.array([[0.0], [1.0], [-1.0], [5.0]])
    y_train = np.array([2, 1, 2, 1])
    # k=2: nearest to 0.4 are 0.0 (label 2) and 1.0 (label 1): a tie, so 1
    assert k_nearest_predict(X_train, y_train, np.array([[0.4]]), 2)[0] == 1
    with pytest.raises(ValueError):
        k_nearest_predict(X_train, y_train, np.array([[0.4]]), 0)


def test_per_class_accuracy(split):
    X_train, X_test, y_train, y_test = split
    cm = confusion_counts(y_test, nearest_neighbor_predict(X_train, y_train, X_test), 10)
    acc = per_class_accuracy(cm)
    assert acc.shape == (10,)
    assert int(np.argmin(acc)) == 9
    assert acc[8] == pytest.approx(40 / 43) and acc[9] == pytest.approx(41 / 45)


def test_learning_curve_rises(split):
    X_train, X_test, y_train, y_test = split
    pts = learning_curve_points(X_train, y_train, X_test, y_test, [10, 100, 1347])
    assert pts[0] < pts[1] < pts[2]
    assert pts[2] == pytest.approx(accuracy(y_test, nearest_neighbor_predict(X_train, y_train, X_test)))
