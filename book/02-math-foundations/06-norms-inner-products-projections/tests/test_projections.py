import math

import numpy as np
import pytest
from scipy.linalg import hilbert

from projections_scratch import (gram_schmidt, inner, lp_norm, lstsq_qr,
                                 project_onto_line, projection_matrix)
from projections_solutions import (compare_solvers, complement_projector, hand_norms,
                                   hand_projections, polyfit_qr)

rng = np.random.default_rng(3)


def test_lp_norms_match_numpy_and_order():
    for _ in range(50):
        x = rng.normal(size=6)
        for p in (1, 2, 3, math.inf):
            assert lp_norm(x, p) == pytest.approx(np.linalg.norm(x, p))
        assert lp_norm(x, math.inf) <= lp_norm(x, 2) <= lp_norm(x, 1) <= math.sqrt(6) * lp_norm(x, 2) + 1e-12
    with pytest.raises(ValueError):
        lp_norm([1, 2], 0.5)


def test_triangle_inequality_and_cauchy_schwarz():
    M = np.array([[2.0, 0.5, 0.0], [0.5, 1.0, 0.2], [0.0, 0.2, 3.0]])
    assert np.all(np.linalg.eigvalsh(M) > 0)
    for _ in range(200):
        x, y = rng.normal(size=3), rng.normal(size=3)
        for p in (1, 2, math.inf):
            assert lp_norm(x + y, p) <= lp_norm(x, p) + lp_norm(y, p) + 1e-12
        for W in (None, M.tolist()):
            assert abs(inner(x, y, W)) <= math.sqrt(inner(x, x, W) * inner(y, y, W)) + 1e-12


def test_projection_onto_line():
    for _ in range(50):
        x, a = rng.normal(size=4), rng.normal(size=4)
        p = np.array(project_onto_line(x, a))
        assert (x - p) @ a == pytest.approx(0, abs=1e-12)
        # p is the closest point on the line
        for t in rng.normal(size=5):
            assert np.linalg.norm(x - p) <= np.linalg.norm(x - t * a) + 1e-12


@pytest.mark.parametrize("modified", [False, True])
def test_gram_schmidt_qr_on_well_conditioned(modified):
    for m, n in [(3, 3), (6, 4), (10, 1)]:
        A = rng.normal(size=(m, n))
        Q, R = gram_schmidt(A, modified)
        assert np.allclose(Q.T @ Q, np.eye(n))
        assert np.allclose(Q @ R, A)
        assert np.allclose(R, np.triu(R))
        Qn, _ = np.linalg.qr(A)
        assert np.allclose(Q @ Q.T, Qn @ Qn.T)


def test_modified_beats_classical():
    eps = 1e-8
    L = np.array([[1, 1, 1], [eps, 0, 0], [0, eps, 0], [0, 0, eps]])
    loss = lambda Q: np.abs(Q.T @ Q - np.eye(Q.shape[1])).max()
    assert loss(gram_schmidt(L, False)[0]) > 0.4
    assert loss(gram_schmidt(L, True)[0]) < 1e-7
    H = hilbert(10)
    assert loss(gram_schmidt(H, True)[0]) < 1e-2 < loss(gram_schmidt(H, False)[0])


def test_dependent_columns_rejected():
    with pytest.raises(ValueError):
        gram_schmidt(np.array([[1.0, 2.0], [2.0, 4.0]]))


def test_projection_matrix_and_least_squares():
    X = np.column_stack([np.ones(20), rng.normal(size=(20, 2))])
    y = rng.normal(size=20)
    P = projection_matrix(X)
    assert np.allclose(P @ P, P) and np.allclose(P, P.T)
    assert np.allclose(P, X @ np.linalg.inv(X.T @ X) @ X.T)
    w = lstsq_qr(X, y)
    assert np.allclose(w, np.linalg.lstsq(X, y, rcond=None)[0])
    resid = y - X @ w
    assert np.allclose(X.T @ resid, 0, atol=1e-12)
    assert resid.sum() == pytest.approx(0, abs=1e-12)
    assert np.allclose(P @ y, X @ w)


def test_hand_answers():
    x = [1, -2, 2]
    assert hand_norms() == (lp_norm(x, 1), lp_norm(x, 2), lp_norm(x, math.inf))
    line, plane = hand_projections()
    assert np.allclose(line, project_onto_line([1, 2, 3], [1, 0, 1]))
    A = np.array([[1, 0], [0, 1], [1, 0]], dtype=float)
    assert np.allclose(plane, projection_matrix(A) @ np.array([1, 2, 3]))


def test_complement_projector():
    A = rng.normal(size=(7, 3))
    C = complement_projector(A)
    P = np.eye(7) - C
    assert np.allclose(C @ C, C) and np.allclose(C, C.T)
    assert np.allclose(C @ A, 0)
    for _ in range(10):
        b = rng.normal(size=7)
        assert (P @ b) @ (C @ b) == pytest.approx(0, abs=1e-12)
        assert np.allclose(P @ b + C @ b, b)


def test_polyfit_qr_matches_numpy():
    x = np.linspace(-1, 2, 30)
    y = np.sin(x) + 0.01 * rng.normal(size=30)
    for d in (0, 1, 3, 5):
        assert np.allclose(polyfit_qr(x, y, d), np.polyfit(x, y, d)[::-1], atol=1e-8)


def test_compare_solvers():
    for d in (4, 8, 10):
        r = compare_solvers(d)
        assert r["cond_AtA"] == pytest.approx(r["cond_A"] ** 2, rel=0.05)
        assert r["lstsq_qr"] < 1e-7
    r = compare_solvers(10)
    assert r["normal_equations"] > 1e3 * r["lstsq_qr"]
    assert r["gs_naive_QTb"] > 1e3 * r["lstsq_qr"]


def test_gram_matrix_of_a_random_basis_is_spd():
    from projections_scratch import gram_matrix
    r = np.random.default_rng(1)
    B = r.normal(size=(5, 3))
    W = np.diag([1.0, 2.0, 0.5, 3.0, 1.5])
    G = gram_matrix(B, W)
    assert np.allclose(G, G.T)
    assert np.linalg.eigvalsh(G).min() > 0
    assert (np.diag(G) > 0).all()
    # the inner product of two vectors with these coordinates is psi^T G phi
    psi, phi = r.normal(size=3), r.normal(size=3)
    assert np.isclose(psi @ G @ phi, (B @ psi) @ W @ (B @ phi))


def test_parallelogram_law_holds_for_l2_and_fails_for_l1_and_linf():
    from projections_scratch import parallelogram_gap
    r = np.random.default_rng(2)
    for _ in range(20):
        x, y = r.normal(size=4), r.normal(size=4)
        assert abs(parallelogram_gap(x, y, 2)) < 1e-9
    e1, e2 = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    assert parallelogram_gap(e1, e2, 1) == pytest.approx(4.0)
    assert parallelogram_gap(e1, e2, math.inf) == pytest.approx(-2.0)


def test_orthogonal_complement_dimensions_and_decomposition():
    from projections_scratch import orthogonal_complement, projection_matrix
    r = np.random.default_rng(3)
    for D, k in [(3, 1), (5, 2), (6, 5)]:
        B = r.normal(size=(D, k))
        Bp = orthogonal_complement(B)
        assert B.shape[1] + Bp.shape[1] == D
        assert np.allclose(B.T @ Bp, 0)
        assert np.allclose(Bp.T @ Bp, np.eye(D - k))
        x = r.normal(size=D)
        P = projection_matrix(B)
        assert np.allclose(x, P @ x + Bp @ (Bp.T @ x))


def test_row_space_is_orthogonal_to_null_space():
    from projections_scratch import orthogonal_complement
    r = np.random.default_rng(4)
    A = r.normal(size=(3, 6))
    N = orthogonal_complement(A.T)          # complement of the row space
    assert N.shape == (6, 3) and np.allclose(A @ N, 0)


def test_function_inner_products_of_trig_functions():
    from projections_scratch import function_inner
    s = lambda k: (lambda t: np.sin(k * t))
    c = lambda k: (lambda t: np.cos(k * t))
    one = lambda t: np.ones_like(t)
    assert abs(function_inner(s(2), s(3), -np.pi, np.pi)) < 1e-6
    assert abs(function_inner(s(2), c(2), -np.pi, np.pi)) < 1e-6
    assert abs(function_inner(one, c(4), -np.pi, np.pi)) < 1e-6
    assert function_inner(s(5), s(5), -np.pi, np.pi) == pytest.approx(np.pi, abs=1e-6)
    assert function_inner(one, one, -np.pi, np.pi) == pytest.approx(2 * np.pi, abs=1e-6)


def test_fourier_projection_matches_known_coefficients_and_residual_is_orthogonal():
    from projections_scratch import fourier_projection, function_inner
    f = lambda t: t
    coef, fit = fourier_projection(f, 4)
    sines = coef[1::2]
    assert np.allclose(sines, [2 * (-1) ** (k + 1) / k for k in range(1, 5)], atol=1e-5)
    for g in (np.sin, lambda t: np.cos(2 * t), lambda t: np.sin(4 * t)):
        assert abs(function_inner(lambda t: f(t) - fit(t), g, -np.pi, np.pi)) < 1e-5


def test_affine_projection_and_hyperplane_distance_against_brute_force():
    from scipy.optimize import minimize
    from projections_scratch import hyperplane_distance, project_affine
    r = np.random.default_rng(5)
    w, b = r.normal(size=4), 0.7
    x = r.normal(size=4)
    x0 = -b * w / (w @ w)                       # a point on the hyperplane
    U = orthogonal_basis = np.linalg.svd(w[None, :])[2][1:].T      # basis of w-perp
    p = project_affine(x, x0, U)
    assert np.isclose(w @ p + b, 0)
    assert np.allclose(U.T @ (x - p), 0)
    brute = minimize(lambda s: np.linalg.norm(x - (x0 + U @ s)), np.zeros(3)).fun
    assert brute == pytest.approx(hyperplane_distance(w, b, x), abs=1e-5)
    assert np.linalg.norm(x - p) == pytest.approx(hyperplane_distance(w, b, x))
