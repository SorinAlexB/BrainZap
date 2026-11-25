import numpy as np
import pytest
import scipy.linalg as sla
import sympy as sp

from linsolve_scratch import (SingularMatrixError, back_substitution, determinant,
                              forward_substitution, gaussian_elimination, inverse,
                              lu_decompose, lu_solve)
from linsolve_solutions import (classify_2x2, pivot_error_experiment,
                                sherman_morrison_solve, solve_tridiagonal)

rng = np.random.default_rng(11)


@pytest.mark.parametrize("n", [1, 2, 3, 6, 15])
def test_elimination_matches_numpy(n):
    for _ in range(10):
        A, b = rng.normal(size=(n, n)), rng.normal(size=n)
        assert np.allclose(gaussian_elimination(A.tolist(), b.tolist()), np.linalg.solve(A, b))


def test_worked_example_exact_with_sympy():
    A = [[2, 1, 1], [4, 3, 3], [8, 7, 9]]
    b = [7, 19, 49]
    exact = sp.Matrix(A).LUsolve(sp.Matrix(b))
    assert list(exact) == [1, 2, 3]
    assert np.allclose(gaussian_elimination(A, b), [1, 2, 3])
    assert sp.Matrix(A).det() == 4
    assert determinant(A) == pytest.approx(4.0)


def test_triangular_solvers():
    U = np.triu(rng.normal(size=(5, 5))) + 3 * np.eye(5)
    L = np.tril(rng.normal(size=(5, 5))) + 3 * np.eye(5)
    c = rng.normal(size=5)
    assert np.allclose(back_substitution(U.tolist(), c.tolist()), sla.solve_triangular(U, c))
    assert np.allclose(forward_substitution(L.tolist(), c.tolist()), sla.solve_triangular(L, c, lower=True))


def test_pivoting_fixes_tiny_pivot():
    A, b = [[1e-20, 1.0], [1.0, 1.0]], [1.0, 2.0]
    assert gaussian_elimination(A, b, pivoting=False, tol=0.0)[0] == 0.0     # wrong
    assert gaussian_elimination(A, b)[0] == pytest.approx(1.0)              # right


def test_lu_reconstructs_and_bounds_multipliers():
    for n in (2, 4, 8):
        A = rng.normal(size=(n, n))
        perm, L, U = lu_decompose(A.tolist())
        L, U = np.array(L), np.array(U)
        assert np.allclose(L @ U, A[perm])
        assert np.allclose(L, np.tril(L)) and np.allclose(U, np.triu(U))
        assert np.all(np.abs(L) <= 1 + 1e-12)
        b = rng.normal(size=n)
        assert np.allclose(lu_solve(perm, L.tolist(), U.tolist(), b.tolist()), np.linalg.solve(A, b))


def test_inverse_and_determinant_match_numpy():
    for n in (1, 2, 3, 5, 7):
        A = rng.normal(size=(n, n))
        assert np.allclose(inverse(A.tolist()), np.linalg.inv(A))
        assert determinant(A.tolist()) == pytest.approx(np.linalg.det(A))
    P = np.eye(4)[[1, 0, 3, 2]]          # two swaps: det +1
    assert determinant(P.tolist()) == pytest.approx(1.0)
    assert determinant(np.eye(3)[[1, 0, 2]].tolist()) == pytest.approx(-1.0)


def test_singular_detected():
    S = [[1, 2], [2, 4]]
    assert determinant(S) == 0.0
    with pytest.raises(SingularMatrixError):
        inverse(S)
    with pytest.raises(SingularMatrixError):
        gaussian_elimination(S, [1, 2])


def test_two_by_two_inverse_formula():
    a, b, c, d = sp.symbols("a b c d")
    M = sp.Matrix([[a, b], [c, d]])
    formula = sp.Matrix([[d, -b], [-c, a]]) / (a * d - b * c)
    assert sp.simplify(M * formula - sp.eye(2)) == sp.zeros(2)


def test_exercise1_hand_answers():
    A, b = [[1, 1, 1], [2, 1, 3], [1, 3, 2]], [6, 13, 13]
    assert np.allclose(gaussian_elimination(A, b), [1, 2, 3])
    assert determinant(A) == pytest.approx(-3.0)
    perm, L, U = lu_decompose(A)
    assert perm == [1, 2, 0]
    assert np.allclose(np.diag(U), [2, 2.5, -0.6])


def test_classify_2x2():
    assert classify_2x2([[1, 1], [1, -1]], [3, 1]) == "unique"
    assert classify_2x2([[1, 2], [2, 4]], [3, 6]) == "infinite"
    assert classify_2x2([[1, 2], [2, 4]], [3, 7]) == "none"
    assert classify_2x2([[0, 0], [0, 0]], [0, 0]) == "infinite"
    assert classify_2x2([[0, 0], [0, 0]], [0, 1]) == "none"
    assert classify_2x2([[0, 0], [1, 2]], [1, 3]) == "none"
    assert classify_2x2([[0, 0], [1, 2]], [0, 3]) == "infinite"


def test_solve_tridiagonal():
    for n in (2, 5, 50):
        lower, upper = rng.normal(size=n - 1), rng.normal(size=n - 1)
        diag = 4 + np.abs(rng.normal(size=n))
        b = rng.normal(size=n)
        A = np.diag(diag) + np.diag(lower, -1) + np.diag(upper, 1)
        assert np.allclose(solve_tridiagonal(lower, diag, upper, b), np.linalg.solve(A, b))


def test_pivot_error_experiment():
    eps = [10.0 ** -k for k in range(2, 21, 2)]
    no_piv, piv = pivot_error_experiment(eps)
    assert max(piv) < 1e-15
    assert no_piv[-1] > 0.5                      # eps = 1e-20: completely wrong
    assert no_piv[3] > 1e-12                     # eps = 1e-8: visibly wrong


def test_sherman_morrison():
    for n in (3, 6):
        A = rng.normal(size=(n, n)) + n * np.eye(n)
        u, v, b = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)
        perm, L, U = lu_decompose(A.tolist())
        x = sherman_morrison_solve(perm, L, U, b.tolist(), u.tolist(), v.tolist())
        assert np.allclose(x, np.linalg.solve(A + np.outer(u, v), b))
