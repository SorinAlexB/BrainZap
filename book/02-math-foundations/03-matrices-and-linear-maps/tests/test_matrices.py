import math

import numpy as np
import pytest
import torch

from matrices_scratch import (det2, identity, matmul, matvec_columns, matvec_rows,
                              polygon_area, rotation, shape, transpose)
from matrices_solutions import best_order, chain_cost, fibonacci, matpow, trace

rng = np.random.default_rng(7)


def rand(m, n):
    return rng.normal(size=(m, n))


@pytest.mark.parametrize("m,k,n", [(1, 1, 1), (2, 3, 4), (5, 1, 5), (7, 6, 3)])
def test_matmul_matches_numpy(m, k, n):
    A, B = rand(m, k), rand(k, n)
    assert np.allclose(matmul(A.tolist(), B.tolist()), A @ B)


def test_matvec_views_agree_with_numpy():
    for m, n in [(1, 4), (3, 3), (6, 2)]:
        A, x = rand(m, n), rng.normal(size=n)
        assert np.allclose(matvec_rows(A.tolist(), list(x)), A @ x)
        assert np.allclose(matvec_columns(A.tolist(), list(x)), A @ x)


def test_shape_errors():
    with pytest.raises(ValueError):
        matmul([[1, 2]], [[1, 2]])
    with pytest.raises(ValueError):
        matvec_rows([[1, 2], [3, 4]], [1, 2, 3])
    with pytest.raises(ValueError):
        shape([[1, 2], [3]])


def test_composition_and_associativity():
    A, B, C = rand(3, 4), rand(4, 5), rand(5, 2)
    x = rng.normal(size=5)
    assert np.allclose(matvec_rows(matmul(A.tolist(), B.tolist()), list(x)), A @ (B @ x))
    left = matmul(matmul(A.tolist(), B.tolist()), C.tolist())
    right = matmul(A.tolist(), matmul(B.tolist(), C.tolist()))
    assert np.allclose(left, right)


def test_transpose_rules_and_identity():
    A, B = rand(3, 4), rand(4, 2)
    assert np.allclose(transpose(A.tolist()), A.T)
    assert np.allclose(transpose(matmul(A.tolist(), B.tolist())),
                       matmul(transpose(B.tolist()), transpose(A.tolist())))
    G = matmul(transpose(A.tolist()), A.tolist())
    assert np.allclose(G, np.array(G).T)
    assert np.allclose(matmul(identity(3), A.tolist()), A)


def test_rotation_properties():
    for theta in np.linspace(-3, 3, 13):
        R = rotation(theta)
        assert det2(R) == pytest.approx(1.0)
        assert np.allclose(matmul(transpose(R), R), np.eye(2), atol=1e-12)
    assert np.allclose(matmul(rotation(0.3), rotation(0.4)), rotation(0.7))


def test_det_is_area_scale_and_multiplicative():
    square = [[0, 0], [1, 0], [1, 1], [0, 1]]
    for _ in range(30):
        M = rand(2, 2).tolist()
        image = [matvec_rows(M, p) for p in square]
        assert polygon_area(image) == pytest.approx(det2(M))
        assert det2(M) == pytest.approx(np.linalg.det(M))
        N = rand(2, 2).tolist()
        assert det2(matmul(M, N)) == pytest.approx(det2(M) * det2(N))


def test_dense_layer_shapes_match_torch():
    torch.manual_seed(0)
    layer = torch.nn.Linear(5, 3)
    X = torch.randn(4, 5)
    W, b = layer.weight.detach().numpy(), layer.bias.detach().numpy()
    ours = np.array(matmul(X.numpy().tolist(), transpose(W.tolist()))) + b
    assert np.allclose(ours, layer(X).detach().numpy(), atol=1e-5)


def test_matpow_and_fibonacci():
    A = rand(3, 3) / 2
    for k in range(0, 9):
        assert np.allclose(matpow(A.tolist(), k), np.linalg.matrix_power(A, k))
    fib = [0, 1]
    while len(fib) < 60:
        fib.append(fib[-1] + fib[-2])
    assert [fibonacci(k) for k in range(60)] == fib
    with pytest.raises(ValueError):
        matpow([[1, 2, 3]], 2)


def test_trace_cyclic_identity():
    for m, n in [(2, 5), (4, 4), (1, 6)]:
        A, B = rand(m, n), rand(n, m)
        AB = matmul(A.tolist(), B.tolist())
        BA = matmul(B.tolist(), A.tolist())
        assert trace(AB) == pytest.approx(trace(BA))
        assert trace(AB) == pytest.approx(np.trace(A @ B))


def test_chain_cost():
    dims = [1000, 10, 1000, 10]
    assert chain_cost(dims, "left") == 2 * 10 ** 7
    assert chain_cost(dims, "right") == 2 * 10 ** 5
    assert best_order(dims) == "right"
    assert best_order([10, 1000, 10, 1000]) == "left"
    with pytest.raises(ValueError):
        chain_cost(dims, "middle")


def test_exercise_hand_answers():
    A = [[1, 0, 2], [-1, 3, 1]]
    B = [[3, 1], [2, 1], [1, 0]]
    assert matmul(A, B) == [[5, 1], [4, 2]]
    assert matmul(B, A) == [[2, 3, 7], [1, 3, 5], [1, 0, 2]]
    reflect, rot90 = [[1, 0], [0, -1]], [[0, -1], [1, 0]]
    M = matmul(reflect, rot90)
    assert M == [[0, -1], [-1, 0]] and det2(M) == -1
