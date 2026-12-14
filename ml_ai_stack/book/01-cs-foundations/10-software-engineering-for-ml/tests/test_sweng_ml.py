import io
import logging
import math

import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from sweng_ml import (Timer, get_logger, grad_check, isclose, matches_hint, minmax_scale,
                      minmax_scale_buggy, mse, mse_buggy, numerical_grad, profile_calls,
                      run_tests, shrink, typechecked)
from sweng_ml_solutions import (assert_close, find_top_k_bug, knn_predict_fast, knn_predict_loops,
                                split_indices, split_violations, split_with_replacement,
                                standardize, top_k, top_k_buggy)

# ------------------------------------------------------------------ chapter code


def test_mse_matches_sklearn_and_catches_broadcasting():
    from sklearn.metrics import mean_squared_error
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=40), rng.normal(size=40)
    assert mse(a, b) == pytest.approx(mean_squared_error(a, b), rel=1e-12)
    col, flat = np.array([[1.0], [2.0], [3.0]]), np.array([1.0, 2.0, 3.0])
    assert mse_buggy(col, flat) == pytest.approx(12 / 9)
    with pytest.raises(ValueError, match="shape mismatch"):
        mse(col, flat)
    with pytest.raises(ValueError):
        mse(np.array([]), np.array([]))


def test_minmax_matches_sklearn_including_constant_column():
    rng = np.random.default_rng(1)
    for x in [rng.normal(size=17), np.array([4.0, 4.0, 4.0]), np.array([2.5])]:
        ref = MinMaxScaler().fit_transform(x.reshape(-1, 1)).ravel()
        np.testing.assert_allclose(minmax_scale(x), ref, atol=1e-15)
    with np.errstate(invalid="ignore"):
        assert np.isnan(minmax_scale_buggy(np.array([1.0, 1.0]))).all()


def test_isclose_matches_numpy():
    rng = np.random.default_rng(2)
    a = rng.normal(size=5000) * 10.0 ** rng.integers(-12, 3, size=5000)
    b = a * (1 + rng.normal(scale=1e-6, size=5000)) + rng.normal(scale=1e-9, size=5000)
    special = [np.nan, np.inf, -np.inf, np.inf, 0.0, 1.0]
    a[:6], b[:6] = special, [np.nan, np.inf, np.inf, 1.0, 0.0, np.inf]
    for rtol, atol in [(1e-7, 0.0), (1e-5, 1e-8), (0.0, 1e-9)]:
        assert np.array_equal(isclose(a, b, rtol, atol), np.isclose(a, b, rtol=rtol, atol=atol))


def test_run_tests_reports_pass_and_fail():
    def test_ok():
        assert 1 + 1 == 2

    def test_bad():
        raise AssertionError("floats")   # a plain raise: pytest rewrites assert messages

    def test_error():
        raise KeyError("x")

    def helper():
        raise AssertionError("not a test, must not run")

    report = run_tests({"test_ok": test_ok, "test_bad": test_bad, "test_error": test_error,
                        "helper": helper, "test_value": 3})
    assert report.passed == ["test_ok"]
    assert report.failed == {"test_bad": "AssertionError: floats", "test_error": "KeyError: 'x'"}
    assert report.summary() == "1 passed, 2 failed"


def test_matches_hint_and_typechecked():
    assert matches_hint(3, float) and matches_hint(np.float64(2.0), float)
    assert not matches_hint("3", float)
    assert matches_hint(None, int | None) and matches_hint(2, int | None)
    assert not matches_hint(2.5, int | None)
    assert matches_hint([1, 2], list[int]) and not matches_hint((1, 2), list[int])
    assert matches_hint(object(), __import__("typing").Any)

    @typechecked
    def f(x: float, n: int = 2) -> float:
        return x * n

    @typechecked
    def g(x: int) -> str:
        return x

    assert f(1.5) == 3.0 and f(3, n=3) == 9
    with pytest.raises(TypeError, match="argument 'x'"):
        f("3")
    with pytest.raises(TypeError, match="argument 'n'"):
        f(1.0, n=2.0)
    with pytest.raises(TypeError, match="return value"):
        g(1)


def test_shrink_finds_minimal_failures():
    def median_buggy(xs):
        return sorted(xs)[len(xs) // 2]

    def fails(v):
        return len(v) > 0 and median_buggy(v) != np.median(v)

    small = shrink([51, 75, 95, 3, 14, 82], fails)
    assert small == [75, 95]
    rng = np.random.default_rng(3)
    for _ in range(100):
        items = rng.integers(0, 50, size=int(rng.integers(2, 30))).tolist()
        needed = set(rng.choice(items, size=2, replace=False).tolist())

        def fails2(v, needed=needed):
            return needed <= set(v)

        out = shrink(items, fails2)
        assert fails2(out) and len(out) == len(needed)
        # 1-minimal: removing any single element makes it pass
        assert all(not fails2(out[:i] + out[i + 1:]) for i in range(len(out)))
    with pytest.raises(ValueError):
        shrink([1, 2], lambda v: False)


def test_numerical_grad_and_grad_check():
    rng = np.random.default_rng(0)
    X, y, w = rng.normal(size=(50, 3)), (rng.random(50) < 0.5).astype(float), rng.normal(size=3)

    def loss(w):
        z = X @ w
        return float(np.mean(np.logaddexp(0, z) - y * z))

    def grad(w):
        return X.T @ (1 / (1 + np.exp(-(X @ w))) - y) / len(y)

    assert grad_check(loss, grad, w) < 1e-6
    assert grad_check(loss, lambda w: grad(w) * len(y), w) == pytest.approx(49 / 51, abs=1e-6)
    # against torch.autograd on a matrix-shaped input
    torch = pytest.importorskip("torch")
    A = rng.normal(size=(2, 3))
    t = torch.tensor(A, requires_grad=True)
    (torch.sin(t) * t ** 2).sum().backward()
    num = numerical_grad(lambda M: float(np.sum(np.sin(M) * M ** 2)), A)
    np.testing.assert_allclose(num, t.grad.numpy(), rtol=1e-6, atol=1e-8)


def test_logger_levels_and_no_duplicate_handlers():
    buf = io.StringIO()
    log = get_logger("swe_test", stream=buf, level=logging.INFO)
    log = get_logger("swe_test", stream=buf, level=logging.INFO)   # second call: still one handler
    log.debug("hidden")
    log.info("loss %.2f", 0.5)
    log.warning("careful")
    assert buf.getvalue() == "INFO swe_test: loss 0.50\nWARNING swe_test: careful\n"
    assert len(log.handlers) == 1


def test_timer_and_profile_calls():
    def leaf(x):
        return x + 1

    def outer(n):
        return sum(leaf(i) for i in range(n))

    result, calls = profile_calls(outer, 300)
    assert result == sum(range(1, 301))
    assert calls["outer"] == 1 and calls["leaf"] == 300
    with Timer() as t:
        math.factorial(2000)
    assert t.seconds >= 0

# ------------------------------------------------------------------ exercises


def test_assert_close():
    assert_close([1.0, 2.0], [1.0, 2.0 + 1e-9])
    assert_close([1e-20], [0.0], atol=1e-12)
    with pytest.raises(AssertionError, match="1 of 1 elements differ"):
        assert_close([1e-20], [0.0])
    with pytest.raises(AssertionError, match="shape mismatch"):
        assert_close(np.zeros(3), np.zeros((3, 1)))
    with pytest.raises(AssertionError, match=r"2 of 3 elements differ; max abs difference 0\.5"):
        assert_close([1.0, 2.5, np.nan], [1.0, 2.0, 0.0])


def test_standardize_matches_sklearn():
    rng = np.random.default_rng(4)
    X = rng.normal(loc=5, scale=3, size=(30, 4))
    X[:, 2] = 7.0
    Z, mean, std = standardize(X)
    np.testing.assert_allclose(Z, StandardScaler().fit_transform(X), atol=1e-12)
    assert std[2] == 0 and not np.isnan(Z).any()
    np.testing.assert_allclose(Z[:, [0, 1, 3]].std(axis=0), 1.0, rtol=1e-12)
    with pytest.raises(ValueError):
        standardize(np.arange(5.0))
    with pytest.raises(ValueError):
        standardize(np.zeros((0, 3)))


def test_split_properties():
    rng = np.random.default_rng(5)
    caught = 0
    for _ in range(200):
        n, frac, seed = int(rng.integers(1, 200)), float(rng.random()), int(rng.integers(1000))
        assert split_violations(split_indices, n, frac, seed) == []
        caught += bool(split_violations(split_with_replacement, n, frac, seed))
    assert caught > 150
    assert "complete" in split_violations(split_with_replacement, 100, 0.5, 0)

    def unseeded(n, frac, seed):
        return split_indices(n, frac, int(np.random.default_rng().integers(10**9)))

    assert "deterministic" in split_violations(unseeded, 100, 0.3, 0)


def test_top_k_bug_found_and_fixed():
    scores, k = find_top_k_bug(seed=0)
    assert k == 0 and len(scores) == 1           # the minimal failure: k = 0, one score
    assert top_k_buggy(scores, k) == [0] and top_k(scores, k) == []
    rng = np.random.default_rng(6)
    for _ in range(300):
        n = int(rng.integers(0, 20))
        s = rng.permutation(1000)[:n].astype(float).tolist()
        k = int(rng.integers(0, n + 1))
        assert top_k(s, k) == np.argsort(s)[::-1][:k].tolist()


def test_knn_fast_matches_loops_and_sklearn():
    rng = np.random.default_rng(7)
    Xtr, ytr = rng.normal(size=(60, 3)), rng.integers(0, 3, size=60)
    Xte = rng.normal(size=(25, 3))
    _, calls = profile_calls(knn_predict_loops, Xtr, ytr, Xte, 5)
    assert calls["sq_dist"] == 25 * 60
    for k in (1, 2, 4, 7):
        assert np.array_equal(knn_predict_fast(Xtr, ytr, Xte, k), knn_predict_loops(Xtr, ytr, Xte, k))
    X, y = load_iris(return_X_y=True)
    idx = np.random.default_rng(8).permutation(len(y))
    tr, te = idx[:100], idx[100:]
    fast = knn_predict_fast(X[tr], y[tr], X[te], 5)
    assert np.array_equal(fast, knn_predict_loops(X[tr], y[tr], X[te], 5))
    sk = KNeighborsClassifier(n_neighbors=5, algorithm="brute").fit(X[tr], y[tr]).predict(X[te])
    assert (fast == sk).mean() >= 0.96
