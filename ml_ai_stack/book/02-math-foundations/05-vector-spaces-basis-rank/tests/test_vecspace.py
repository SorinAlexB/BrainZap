import numpy as np
import pytest
import sympy as sp
from scipy.linalg import null_space as sp_null_space

from vecspace_scratch import (column_space_basis, coordinates, is_independent, null_space,
                              rank, rref)
from vecspace_solutions import (general_solution, rank_product_experiment,
                                subspace_answers, to_shifted_basis)

rng = np.random.default_rng(5)


def test_rref_matches_sympy_on_integer_matrices():
    for _ in range(30):
        m, n = rng.integers(1, 6, size=2)
        A = rng.integers(-3, 4, size=(m, n))
        R, piv = rref(A.tolist())
        R_ex, piv_ex = sp.Matrix(A.tolist()).rref()
        assert tuple(piv) == piv_ex
        assert np.allclose(R, np.array(R_ex.tolist(), dtype=float), atol=1e-9)


def test_rank_matches_numpy_on_low_rank_products():
    for r in range(0, 5):
        A = rng.normal(size=(7, r)) @ rng.normal(size=(r, 6)) if r else np.zeros((7, 6))
        assert rank(A.tolist()) == np.linalg.matrix_rank(A) == r


def test_null_space_vectors_and_rank_nullity():
    for _ in range(20):
        A = rng.integers(-2, 3, size=(rng.integers(1, 5), rng.integers(1, 7))).astype(float)
        N = null_space(A.tolist())
        for v in N:
            assert np.allclose(A @ np.array(v), 0, atol=1e-9)
        assert rank(A.tolist()) + len(N) == A.shape[1]
        assert len(N) == sp_null_space(A).shape[1]
        if N:
            assert np.linalg.matrix_rank(np.array(N)) == len(N)


def test_column_space_basis_spans_columns():
    A = np.array([[1, 2, 0, 1], [2, 4, 1, 3], [3, 6, 1, 4]], dtype=float)
    C = np.array(column_space_basis(A.tolist())).T
    assert C.shape == (3, 2)
    for j in range(4):    # every column of A is a combination of the basis
        coef, res, *_ = np.linalg.lstsq(C, A[:, j], rcond=None)
        assert np.allclose(C @ coef, A[:, j])


def test_independence_and_coordinates():
    assert is_independent([[1, 0, 1], [0, 1, 1]])
    assert not is_independent([[1, 0, 1], [0, 1, 1], [2, 3, 5]])
    assert not is_independent([[0, 0, 0]])
    B = rng.normal(size=(4, 4))
    x = rng.normal(size=4)
    c = coordinates([list(col) for col in B.T], list(x))
    assert np.allclose(B @ np.array(c), x)
    with pytest.raises(ValueError):
        coordinates([[1, 2], [2, 4]], [1, 1])


def test_rank_of_gram_matrix_equals_rank():
    for r in (1, 2, 3):
        X = rng.normal(size=(10, r)) @ rng.normal(size=(r, 5))
        assert rank((X.T @ X).tolist(), tol=1e-9) == rank(X.tolist()) == r


def test_dummy_variable_trap():
    colors = ["red", "green", "blue", "green", "red", "blue"]
    X = [[1.0, float(i)] + [1.0 if c == lv else 0.0 for lv in ("red", "green", "blue")]
         for i, c in enumerate(colors)]
    assert rank(X) == 4
    N = null_space(X)
    assert len(N) == 1 and np.allclose(N[0], [-1, 0, 1, 1, 1])


def test_subspace_answers():
    assert subspace_answers() == {"a": True, "b": False, "c": False, "d": True}
    assert (1 * 0) >= 0 and (0 * -1) >= 0 and (1 * -1) < 0   # the counterexample in (b)


def test_exercise2_by_hand():
    B = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    R, piv = rref(B)
    assert np.allclose(R, [[1, 0, -1], [0, 1, 2], [0, 0, 0]], atol=1e-12)
    assert rank(B) == 2
    assert np.allclose(null_space(B), [[1, -2, 1]])


def test_general_solution():
    A = [[1, 2, 0, 1], [2, 4, 1, 3], [3, 6, 1, 4]]
    b = [4, 10, 14]
    x_p, N = general_solution(A, b)
    assert np.allclose(np.array(A) @ np.array(x_p), b)
    assert len(N) == 2
    for c in rng.normal(size=(5, 2)):
        x = np.array(x_p) + c[0] * np.array(N[0]) + c[1] * np.array(N[1])
        assert np.allclose(np.array(A) @ x, b)
    assert general_solution(A, [1, 0, 0]) is None
    x_u, N_u = general_solution([[2, 1], [1, -1]], [3, 0])
    assert np.allclose(x_u, [1, 1]) and N_u == []


def test_rank_of_product_bound():
    for seed in range(10):
        ra, rb, rab = rank_product_experiment(seed)
        assert (ra, rb) == (3, 2)
        assert rab <= min(ra, rb)


def test_shifted_basis():
    for _ in range(20):
        a = rng.normal(size=rng.integers(1, 6))
        s = float(rng.normal())
        d = to_shifted_basis(list(a), s)
        for t in np.linspace(-2, 2, 7):
            assert sum(aj * t ** j for j, aj in enumerate(a)) == pytest.approx(
                sum(dk * (t - s) ** k for k, dk in enumerate(d)), abs=1e-9)
    t = sp.symbols("t")
    p = 3 + 2 * t - 5 * t ** 2 + t ** 3
    d = to_shifted_basis([3, 2, -5, 1], 2)
    taylor = [sp.diff(p, t, k).subs(t, 2) / sp.factorial(k) for k in range(4)]
    assert np.allclose(d, [float(v) for v in taylor])


def test_minus_one_trick_gives_a_null_space_basis():
    from vecspace_scratch import null_space_minus_one
    for seed in range(5):
        r = np.random.default_rng(seed)
        A = r.integers(-2, 3, size=(4, 6)).astype(float)
        A[3] = A[0] + A[1]                       # force a dependent row
        R, pivots = rref(A.tolist())
        basis = np.array(null_space_minus_one(R, pivots))
        assert len(basis) == 6 - rank(A.tolist())
        assert np.allclose(A @ basis.T, 0)
        reference = sp_null_space(A)
        assert reference.shape[1] == len(basis)
        assert np.linalg.matrix_rank(np.hstack([reference, basis.T])) == len(basis)


def test_affine_parametrize_points_solve_the_system():
    from vecspace_scratch import affine_parametrize
    A = np.array([[1.0, 2, 0, 1], [2, 4, 1, 3], [3, 6, 1, 4]])
    b = A @ np.array([1.0, 1, 1, 1])
    x_p, basis = affine_parametrize(A.tolist(), b.tolist())
    assert np.allclose(A @ x_p, b)
    r = np.random.default_rng(0)
    for _ in range(10):
        c = r.normal(size=len(basis))
        assert np.allclose(A @ (x_p + c @ np.array(basis)), b)


def test_affine_parametrize_rejects_inconsistent_systems():
    from vecspace_scratch import affine_parametrize
    with pytest.raises(ValueError):
        affine_parametrize([[1.0, 1.0], [2.0, 2.0]], [1.0, 3.0])


def test_group_axioms_on_modular_arithmetic():
    from vecspace_scratch import group_axioms
    add = group_axioms(list(range(5)), lambda a, b: (a + b) % 5)
    assert all(add.values())
    mul = group_axioms(list(range(5)), lambda a, b: (a * b) % 5)
    assert mul["closure"] and not mul["inverses"]
    assert all(group_axioms([1, 2, 3, 4], lambda a, b: (a * b) % 5).values())


def test_gl2_over_gf2_is_a_non_abelian_group():
    import itertools
    from vecspace_scratch import group_axioms

    def mul(P, Q):
        return tuple(tuple(sum(P[i][k] * Q[k][j] for k in range(2)) % 2 for j in range(2)) for i in range(2))

    mats = [((a, b), (c, d)) for a, b, c, d in itertools.product([0, 1], repeat=4) if (a * d - b * c) % 2 == 1]
    res = group_axioms(mats, mul)
    assert len(mats) == 6
    assert res["closure"] and res["associative"] and res["inverses"] and not res["abelian"]
