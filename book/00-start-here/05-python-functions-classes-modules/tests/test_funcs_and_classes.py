import itertools
import statistics

import numpy as np
import pytest
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.preprocessing import MinMaxScaler as SkMinMaxScaler

from funcs_and_classes import MajorityClassifier, MeanRegressor, Model, RunningStats, batches
from funcs_and_classes_solutions import (MergeableStats, MinMaxScaler, count_words, merge,
                                         summarize, windows)


def test_batches_cover_everything_in_order():
    items = list(range(23))
    out = list(batches(items, 5))
    assert [len(b) for b in out] == [5, 5, 5, 5, 3]
    assert [x for b in out for x in b] == items
    assert list(batches([], 4)) == []
    with pytest.raises(ValueError):
        list(batches(items, 0))


def test_running_stats_matches_numpy_and_statistics():
    rng = np.random.default_rng(0)
    xs = list(rng.normal(50, 10, size=500))
    rs = RunningStats().update(xs)
    assert len(rs) == 500
    assert rs.mean == pytest.approx(np.mean(xs))
    assert rs.variance() == pytest.approx(np.var(xs))
    assert rs.variance(ddof=1) == pytest.approx(statistics.variance(xs))
    assert rs.std(ddof=1) == pytest.approx(np.std(xs, ddof=1))
    with pytest.raises(ValueError):
        RunningStats().update([1.0]).variance(ddof=1)


def test_running_stats_is_stable_with_large_offset():
    xs = [1e9 + 4, 1e9 + 7, 1e9 + 13, 1e9 + 16]
    assert RunningStats().update(xs).variance() == pytest.approx(22.5, abs=1e-6)


def test_baselines_match_sklearn_dummies():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 3)).tolist()
    y_class = rng.integers(0, 3, size=40).tolist()
    y_value = rng.normal(size=40).tolist()
    clf = MajorityClassifier().fit(X, y_class)
    sk = DummyClassifier(strategy="most_frequent").fit(X, y_class)
    assert clf.predict(X) == list(sk.predict(X))
    assert clf.score(X, y_class) == pytest.approx(sk.score(X, y_class))
    reg = MeanRegressor().fit(X, y_value)
    skr = DummyRegressor().fit(X, y_value)
    assert reg.predict(X) == pytest.approx(list(skr.predict(X)))
    X_test, y_test = rng.normal(size=(10, 3)).tolist(), rng.normal(size=10).tolist()
    assert reg.score(X_test, y_test) == pytest.approx(skr.score(X_test, y_test))


def test_model_interface():
    assert issubclass(MajorityClassifier, Model) and issubclass(MeanRegressor, Model)
    with pytest.raises(NotImplementedError):
        Model().fit([[0]], [0])
    assert MajorityClassifier().fit([[0]] * 4, ["b", "a", "b", "a"]).label_ == "a"  # tie -> smallest
    with pytest.raises(ValueError):
        MeanRegressor().fit([[0], [1]], [3.0, 3.0]).score([[0], [1]], [3.0, 3.0])


def test_summarize():
    assert summarize(1, 2, 4) == "min=1.00 max=4.00 mean=2.33"
    assert summarize(1, 2, 4, precision=1, unit="kg") == "min=1.0 max=4.0 mean=2.3 kg"
    with pytest.raises(ValueError):
        summarize()


def test_count_words_is_fresh_each_call():
    assert count_words(["a", "b", "a"]) == {"a": 2, "b": 1}
    assert count_words(["a"]) == {"a": 1}
    shared = {"z": 1}
    assert count_words(["z"], shared) == {"z": 2}


def test_windows():
    assert list(windows([1, 2, 3, 4], 2)) == [(1, 2), (2, 3), (3, 4)]
    assert list(windows("abc", 3)) == [("a", "b", "c")]
    assert list(windows([1, 2], 3)) == []
    assert len(list(windows(range(100), 7))) == 94
    with pytest.raises(ValueError):
        list(windows([1], 0))


def test_windows_streams_from_iterators():
    assert list(windows(iter(range(5)), 2)) == [(0, 1), (1, 2), (2, 3), (3, 4)]
    first = list(itertools.islice(windows(itertools.count(), 3), 3))
    assert first == [(0, 1, 2), (1, 2, 3), (2, 3, 4)]


def test_min_max_scaler_matches_sklearn():
    rng = np.random.default_rng(2)
    train, test = rng.normal(size=30), rng.normal(size=10)
    ours = MinMaxScaler().fit(train)
    sk = SkMinMaxScaler().fit(train.reshape(-1, 1))
    assert ours.transform(test) == pytest.approx(sk.transform(test.reshape(-1, 1)).ravel().tolist())
    assert MinMaxScaler().fit([5, 5]).transform([5, 7]) == [0.0, 0.0]


def test_merge_equals_single_pass():
    rng = np.random.default_rng(3)
    xs = list(rng.normal(3, 2, size=301))
    for cut in [0, 1, 150, 300, 301]:
        a, b = RunningStats().update(xs[:cut]), RunningStats().update(xs[cut:])
        m = merge(a, b)
        assert m.n == 301
        assert m.mean == pytest.approx(np.mean(xs))
        assert m.variance() == pytest.approx(np.var(xs))
    s = MergeableStats().update(xs[:100]) + MergeableStats().update(xs[100:])
    assert isinstance(s, MergeableStats) and s.variance(ddof=1) == pytest.approx(np.var(xs, ddof=1))
    assert merge(RunningStats(), RunningStats()).n == 0
