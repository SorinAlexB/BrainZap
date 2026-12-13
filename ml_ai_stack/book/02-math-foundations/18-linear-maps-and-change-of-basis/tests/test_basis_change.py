import numpy as np
import pytest
import sympy as sp

from basis_change import (AffineMap, basis_change_matrix, change_basis, char_poly_coefficients,
                          classify_map, coordinates, transformation_matrix)
from basis_change_solutions import (affine_fixed_point, classify_exercise, derivative_matrix,
                                    maybe_similar, rank_normal_form_bases, reflection_matrix)

rng = np.random.default_rng(5)


def random_basis(n):
    while True:
        B = rng.normal(size=(n, n))
        if abs(np.linalg.det(B)) > 0.1:
            return B


def test_coordinates_reconstruct_the_vector():
    B = random_basis(4)
    v = rng.normal(size=4)
    assert np.allclose(B @ coordinates(B, v), v)


def test_transformation_matrix_in_standard_bases_is_the_matrix():
    M = rng.normal(size=(3, 5))
    assert np.allclose(transformation_matrix(lambda v: M @ v, np.eye(5), np.eye(3)), M)


@pytest.mark.parametrize("m,n", [(2, 2), (3, 3), (2, 4), (5, 3)])
def test_change_of_basis_matches_direct_construction(m, n):
    M = rng.normal(size=(m, n))
    phi = lambda v: M @ v
    B, Bt = np.eye(n), random_basis(n)
    C, Ct = np.eye(m), random_basis(m)
    A = transformation_matrix(phi, B, C)
    direct = transformation_matrix(phi, Bt, Ct)
    S, T = basis_change_matrix(B, Bt), basis_change_matrix(C, Ct)
    assert np.allclose(change_basis(A, S, T), direct)


def test_derivative_example_from_the_chapter():
    D = lambda c: np.array([c[1], 2 * c[2], 0.0])
    E = np.eye(3)
    B2 = np.array([[1.0, 1, 1], [0, 1, 1], [0, 0, 1]])
    assert np.allclose(transformation_matrix(D, E, E), [[0, 1, 0], [0, 0, 2], [0, 0, 0]])
    assert np.allclose(transformation_matrix(D, B2, B2), [[0, 1, -1], [0, 0, 2], [0, 0, 0]])


def test_similarity_preserves_det_trace_charpoly_rank():
    A = rng.normal(size=(5, 5))
    S = random_basis(5)
    A2 = np.linalg.inv(S) @ A @ S
    assert np.isclose(np.linalg.det(A), np.linalg.det(A2))
    assert np.isclose(np.trace(A), np.trace(A2))
    assert np.allclose(char_poly_coefficients(A), char_poly_coefficients(A2))
    assert np.linalg.matrix_rank(A) == np.linalg.matrix_rank(A2)


def test_eigenbasis_diagonalizes_a_symmetric_matrix():
    A = np.array([[2.0, 1.0], [1.0, 2.0]])
    V = np.array([[1.0, 1.0], [1.0, -1.0]])
    assert np.allclose(change_basis(A, V, V), np.diag([3.0, 1.0]))


def test_sympy_agrees_on_diagonalizability():
    assert sp.Matrix([[2, 1], [1, 2]]).is_diagonalizable()
    assert not sp.Matrix([[1, 1], [0, 1]]).is_diagonalizable()


def test_classify_map_counts_rank():
    assert classify_map(np.array([[1.0, 0, 1], [0, 1, 1]])) == {"injective": False, "surjective": True, "bijective": False}
    assert classify_map(np.array([[1.0, 0], [0, 1], [1, 1]]))["injective"]
    assert classify_map(np.eye(3))["bijective"]
    assert not any(classify_map(np.array([[1.0, 2], [2, 4]])).values())


def test_inverse_of_a_linear_bijection_is_linear():
    A = random_basis(4)
    x, y = rng.normal(size=4), rng.normal(size=4)
    inv = lambda v: np.linalg.solve(A, v)
    assert np.allclose(inv(2.5 * x - 1.5 * y), 2.5 * inv(x) - 1.5 * inv(y))


def test_affine_composition_inverse_and_parallelism():
    f = AffineMap(rng.normal(size=(3, 3)), rng.normal(size=3))
    g = AffineMap(rng.normal(size=(3, 3)), rng.normal(size=3))
    x = rng.normal(size=3)
    assert np.allclose(f.then(g)(x), g(f(x)))
    assert np.allclose(f.inverse()(f(x)), x)
    u, p, q = rng.normal(size=3), rng.normal(size=3), rng.normal(size=3)
    assert np.allclose(f(p + u) - f(p), f(q + u) - f(q))


def test_two_affine_layers_collapse_to_one():
    l1 = AffineMap(rng.normal(size=(4, 3)), rng.normal(size=4))
    l2 = AffineMap(rng.normal(size=(2, 4)), rng.normal(size=2))
    both = l1.then(l2)
    assert both.A.shape == (2, 3)
    x = rng.normal(size=3)
    assert np.allclose(both(x), l2(l1(x)))


def test_exercise_classification_and_derivative_matrix():
    ans = classify_exercise()
    assert ans == {"a": (False, False), "b": (False, True), "c": (True, False), "d": (True, True)}
    D = derivative_matrix(3)
    assert D.shape == (3, 4) and np.linalg.matrix_rank(D) == 3
    coeffs = np.array([1.0, 3.0, 3.0, 1.0])            # (x + 1)^3
    assert np.allclose(D @ coeffs, [3.0, 6.0, 3.0])    # 3 (x + 1)^2


def test_reflection_matrix_properties():
    u = np.array([2.0, 1.0])
    R = reflection_matrix(u)
    assert np.allclose(R, R.T) and np.allclose(R @ R, np.eye(2))
    assert np.allclose(R @ u, u) and np.isclose(np.linalg.det(R), -1.0)


def test_maybe_similar_is_only_necessary():
    shear = np.array([[1.0, 1.0], [0.0, 1.0]])
    assert maybe_similar(np.eye(2), shear)
    assert not maybe_similar(np.eye(2), 2 * np.eye(2))
    S = random_basis(3)
    A = rng.normal(size=(3, 3))
    assert maybe_similar(A, np.linalg.inv(S) @ A @ S)


def test_rank_normal_form_bases():
    A = rng.normal(size=(5, 3)) @ rng.normal(size=(3, 6))          # rank 3, shape 5 x 6
    S, T = rank_normal_form_bases(A)
    expected = np.zeros((5, 6))
    expected[:3, :3] = np.eye(3)
    assert np.allclose(np.linalg.solve(T, A @ S), expected, atol=1e-8)


def test_affine_fixed_point():
    A = np.array([[0.5, 0.1], [0.0, 0.3]])
    b = np.array([1.0, 2.0])
    x = affine_fixed_point(A, b)
    assert np.allclose(A @ x + b, x)
    y = np.zeros(2)
    for _ in range(200):
        y = A @ y + b
    assert np.allclose(y, x)
