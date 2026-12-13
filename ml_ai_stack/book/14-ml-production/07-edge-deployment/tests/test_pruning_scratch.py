import numpy as np
import pytest
from scipy import sparse

from pruning_scratch import (breakeven_density, csr_bytes, dense_bytes, global_magnitude_masks,
                             magnitude_mask, prune_hidden_units, sparsity)


def test_magnitude_mask_exact_sparsity_and_keeps_largest():
    W = np.array([[0.1, -5.0, 0.3], [2.0, -0.2, 0.05]])
    m = magnitude_mask(W, 0.5)
    assert m.sum() == 3 and sparsity(W * m) == 0.5
    assert set(np.abs(W[m])) == {5.0, 2.0, 0.3}
    assert magnitude_mask(W, 0.0).all() and not magnitude_mask(W, 1.0).any()


def test_global_masks_prune_small_layer_more():
    a = np.full((4, 4), 0.01)
    b = np.full((4, 4), 1.0)
    ma, mb = global_magnitude_masks([a, b], 0.5)
    assert not ma.any() and mb.all()
    assert sum(m.size - m.sum() for m in (ma, mb)) == 16


def test_prune_hidden_units_shapes_and_function():
    rng = np.random.default_rng(0)
    W1, b1, W2 = rng.normal(size=(10, 6)), rng.normal(size=10), rng.normal(size=(3, 10))
    a, b, c, keep = prune_hidden_units(W1, b1, W2, 0.5)
    assert a.shape == (5, 6) and b.shape == (5,) and c.shape == (3, 5)
    assert np.all(np.diff(keep) > 0)
    norms = np.linalg.norm(W1, axis=1)
    assert norms[keep].min() >= np.delete(norms, keep).max()
    # zeroing the dropped units in the full network gives the same output as the small network
    x = rng.normal(size=(4, 6))
    W1z, W2z = W1.copy(), W2.copy()
    drop = np.setdiff1d(np.arange(10), keep)
    W1z[drop], b1z = 0, b1.copy()
    b1z[drop] = 0
    full = np.maximum(x @ W1z.T + b1z, 0) @ W2z.T
    small = np.maximum(x @ a.T + b, 0) @ c.T
    np.testing.assert_allclose(full, small)
    assert prune_hidden_units(W1, b1, W2, 0.0)[0].shape[0] == 1      # always keeps one unit


def test_csr_bytes_matches_scipy():
    rng = np.random.default_rng(1)
    W = rng.normal(size=(40, 60)).astype(np.float32)
    W[rng.random(W.shape) < 0.7] = 0
    M = sparse.csr_matrix(W)
    scipy_bytes = M.data.nbytes + M.indices.nbytes + M.indptr.nbytes
    assert csr_bytes(40, M.nnz, 4, 4) == scipy_bytes
    assert scipy_bytes < dense_bytes(40, 60, 4)


def test_breakeven_density():
    assert breakeven_density(4, 4) == 0.5
    assert breakeven_density(1, 4) == pytest.approx(0.2)
    d = 0.5
    rows, cols = 1000, 1000
    nnz = int(d * rows * cols)
    assert abs(csr_bytes(rows, nnz, 4) - dense_bytes(rows, cols, 4)) < 0.01 * dense_bytes(rows, cols, 4)
