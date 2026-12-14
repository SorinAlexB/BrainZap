import numpy as np
import pytest
from scipy.spatial.distance import cdist
from scipy.special import softmax as scipy_softmax
from sklearn.preprocessing import StandardScaler

from numpy_essentials import (matmul_loops, one_hot, pairwise_sq_dists, pairwise_sq_dists_loops,
                              softmax, standardize, standardize_loops)
from numpy_essentials_solutions import (bootstrap_means, broadcast_shape, kmeans_step,
                                        moving_average, normalize_rows)


def test_standardize_versions_agree_with_sklearn():
    X = np.random.default_rng(0).normal(3, 2, size=(50, 4))
    assert np.allclose(standardize(X), standardize_loops(X.tolist()))
    assert np.allclose(standardize(X), StandardScaler().fit_transform(X))


def test_pairwise_versions_agree_with_scipy():
    rng = np.random.default_rng(1)
    A, B = rng.normal(size=(7, 3)), rng.normal(size=(5, 3))
    ref = cdist(A, B, "sqeuclidean")
    assert np.allclose(pairwise_sq_dists(A, B), ref)
    assert np.allclose(pairwise_sq_dists_loops(A.tolist(), B.tolist()), ref)
    D = pairwise_sq_dists(A, A)
    assert (D >= 0).all() and np.allclose(np.diag(D), 0, atol=1e-12)


def test_softmax_properties():
    rng = np.random.default_rng(2)
    z = rng.normal(size=(4, 6)) * 50
    p = softmax(z, axis=1)
    assert np.allclose(p, scipy_softmax(z, axis=1))
    assert np.allclose(p.sum(axis=1), 1) and (p >= 0).all()
    assert np.allclose(softmax(z + 1000, axis=1), p)          # shift invariance
    assert np.isfinite(softmax(np.array([1e4, 0.0]))).all()   # no overflow
    assert np.allclose(softmax(z, axis=0).sum(axis=0), 1)


def test_one_hot():
    out = one_hot(np.array([2, 0, 1, 2]), 3)
    assert out.shape == (4, 3)
    assert (out.argmax(axis=1) == [2, 0, 1, 2]).all() and (out.sum(axis=1) == 1).all()
    assert one_hot(np.array([], dtype=int), 2).shape == (0, 2)


def test_matmul_loops_matches_at():
    rng = np.random.default_rng(3)
    A, B = rng.normal(size=(3, 4)), rng.normal(size=(4, 2))
    assert np.allclose(matmul_loops(A.tolist(), B.tolist()), A @ B)
    with pytest.raises(ValueError):
        matmul_loops(A.tolist(), A.tolist())


def test_exercise_1_shapes():
    assert (np.zeros((4, 3)) + np.ones(3)).shape == (4, 3)
    with pytest.raises(ValueError):
        np.zeros((4, 3)) + np.ones(4)
    assert (np.zeros((4, 1)) * np.ones((1, 5))).shape == (4, 5)
    assert np.zeros((2, 3, 4)).sum(axis=1).shape == (2, 4)
    assert (np.zeros((5, 2)) @ np.zeros((2, 7))).shape == (5, 7)
    assert np.zeros(6).reshape(2, -1).T.shape == (3, 2)


def test_normalize_rows():
    X = np.array([[3.0, 4.0], [0.0, 0.0], [1.0, 1.0]])
    out = normalize_rows(X)
    assert np.allclose(out[0], [0.6, 0.8]) and (out[1] == 0).all()
    assert np.allclose(np.linalg.norm(out[[0, 2]], axis=1), 1)


def test_broadcast_shape_matches_numpy():
    rng = np.random.default_rng(4)
    for _ in range(500):
        a = tuple(int(v) for v in rng.choice([1, 2, 3], size=rng.integers(0, 4)))
        b = tuple(int(v) for v in rng.choice([1, 2, 3], size=rng.integers(0, 4)))
        try:
            expected = np.broadcast_shapes(a, b)
        except ValueError:
            with pytest.raises(ValueError):
                broadcast_shape(a, b)
        else:
            assert broadcast_shape(a, b) == expected
    assert broadcast_shape((), ()) == ()


def test_moving_average():
    x = np.random.default_rng(5).normal(size=40)
    for w in [1, 3, 7, 40]:
        assert np.allclose(moving_average(x, w), np.convolve(x, np.ones(w) / w, mode="valid"))
    assert np.allclose(moving_average([1, 2, 3, 4], 2), [1.5, 2.5, 3.5])
    with pytest.raises(ValueError):
        moving_average([1, 2], 3)


def test_bootstrap_means_reproducible_and_sane():
    x = np.arange(20.0)
    a, b = bootstrap_means(x, 200, seed=0), bootstrap_means(x, 200, seed=0)
    assert a.shape == (200,) and np.array_equal(a, b)
    assert not np.array_equal(a, bootstrap_means(x, 200, seed=1))
    assert x.min() <= a.min() and a.max() <= x.max()
    assert abs(a.mean() - x.mean()) < 0.5
    rng = np.random.default_rng(0)  # same draws, written as a loop
    idx = rng.integers(0, 20, size=(200, 20))
    assert np.allclose(a, [x[row].mean() for row in idx])


def test_kmeans_step_matches_loop_and_converges():
    rng = np.random.default_rng(6)
    X = np.vstack([rng.normal(0, 0.5, size=(50, 2)), rng.normal(5, 0.5, size=(50, 2))])
    C = np.array([[1.0, 1.0], [4.0, 4.0], [100.0, 100.0]])   # third centre gets no points
    labels, new = kmeans_step(X, C)
    for j in range(3):
        pts = X[labels == j]
        expected = pts.mean(axis=0) if len(pts) else C[j]
        assert np.allclose(new[j], expected)
    assert np.allclose(new[2], [100, 100])
    assert (labels == cdist(X, C, "sqeuclidean").argmin(axis=1)).all()   # independent check
    for _ in range(10):
        labels, C = kmeans_step(X, C)
    assert np.allclose(sorted(C[:2, 0]), [X[:50, 0].mean(), X[50:, 0].mean()])
    assert set(labels[:50]) == {0} and set(labels[50:]) == {1}
