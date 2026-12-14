import numpy as np
import pytest
from scipy.linalg import pinv as sp_pinv

from svd_scratch import condition_number, low_rank_approx, pinv_via_svd, svd_via_eig
from svd_solutions import (eig_route_errors, hand_svds, rank_for_energy,
                           singular_values_of_symmetric, svd_via_power)

rng = np.random.default_rng(8)


@pytest.mark.parametrize("m,n", [(2, 2), (6, 4), (4, 6), (10, 3)])
def test_svd_via_eig_reconstructs_and_matches_library(m, n):
    A = rng.normal(size=(m, n))
    U, s, Vt = svd_via_eig(A)
    assert np.allclose((U * s) @ Vt, A)
    assert np.allclose(U.T @ U, np.eye(len(s)))
    assert np.allclose(Vt @ Vt.T, np.eye(len(s)))
    assert np.allclose(s, np.linalg.svd(A, compute_uv=False)[:len(s)])


def test_worked_example():
    A = np.array([[3.0, 0.0], [4.0, 5.0]])
    U, s, Vt = svd_via_eig(A)
    assert np.allclose(s, [3 * np.sqrt(5), np.sqrt(5)])
    assert np.isclose(abs(U[:, 0] @ np.array([1, 3]) / np.sqrt(10)), 1.0)
    assert np.isclose(s.prod(), abs(np.linalg.det(A)))


def test_rank_deficient_compact_svd():
    R = rng.normal(size=(7, 2)) @ rng.normal(size=(2, 5))
    U, s, Vt = svd_via_eig(R, rel_tol=1e-6)
    assert len(s) == 2
    assert np.allclose((U * s) @ Vt, R)


def test_eckart_young_errors():
    A = rng.normal(size=(30, 20))
    s = np.linalg.svd(A, compute_uv=False)
    for k in (0, 1, 5, 19, 20):
        Ak = low_rank_approx(A, k)
        assert np.linalg.matrix_rank(Ak) == k
        assert np.linalg.norm(A - Ak, "fro") == pytest.approx(np.sqrt((s[k:] ** 2).sum()), abs=1e-9)
        if k < 20:
            assert np.linalg.norm(A - Ak, 2) == pytest.approx(s[k])
    # no random rank-5 matrix beats the truncation
    best = np.linalg.norm(A - low_rank_approx(A, 5), "fro")
    for _ in range(20):
        B = rng.normal(size=(30, 5)) @ rng.normal(size=(5, 20))
        assert np.linalg.norm(A - B, "fro") >= best


def test_pinv_and_min_norm():
    for shape in [(3, 4), (5, 3), (4, 4)]:
        A = rng.normal(size=shape)
        assert np.allclose(pinv_via_svd(A), sp_pinv(A))
    A = np.array([[1.0, 2, 0, 1], [2, 4, 1, 3], [3, 6, 1, 4]])
    b = A @ np.ones(4)
    x = pinv_via_svd(A) @ b
    assert np.allclose(A @ x, b)
    assert np.linalg.norm(x) < 2.0
    assert np.allclose(x, np.linalg.lstsq(A, b, rcond=None)[0])


def test_condition_number_and_squaring():
    A = rng.normal(size=(6, 6))
    assert condition_number(A) == pytest.approx(np.linalg.cond(A))
    assert condition_number(A.T @ A) == pytest.approx(condition_number(A) ** 2, rel=1e-6)
    assert condition_number(np.array([[1.0, 2.0], [2.0, 4.0]])) > 1e15


def test_lauchli_failure():
    d = 1e-8
    L = np.array([[1.0, 1.0], [d, 0.0], [0.0, d]])
    assert np.array_equal(L.T @ L, np.ones((2, 2)))
    s_lib = np.linalg.svd(L, compute_uv=False)
    assert s_lib[1] == pytest.approx(d, rel=1e-6)
    _, s_eig, _ = svd_via_eig(L)
    assert len(s_eig) == 1          # the small singular value is gone


def test_pca_equals_svd_of_centred_data():
    from sklearn.decomposition import PCA
    X = rng.normal(size=(100, 4)) @ rng.normal(size=(4, 4))
    Xc = X - X.mean(axis=0)
    _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    p = PCA().fit(X)
    assert np.allclose(p.explained_variance_, s ** 2 / 99)
    assert np.allclose(np.abs(p.components_ @ Vt.T), np.eye(4), atol=1e-8)


def test_hand_svds():
    h = hand_svds()
    assert np.allclose(np.linalg.svd(np.diag([2.0, -3.0]), compute_uv=False), h["diag"])
    assert np.allclose(np.linalg.svd(np.ones((2, 2)), compute_uv=False), h["ones"], atol=1e-12)


def test_singular_values_of_symmetric_and_orthogonal():
    Q, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    eigs = np.array([3.0, -4.0, 0.5, -0.1, 2.0])
    S = Q @ np.diag(eigs) @ Q.T
    assert np.allclose(singular_values_of_symmetric(eigs), np.linalg.svd(S, compute_uv=False))
    assert np.allclose(np.linalg.svd(Q, compute_uv=False), 1.0)


def test_svd_via_power():
    A = rng.normal(size=(12, 8))
    U, s, Vt = svd_via_power(A, 3)
    U_l, s_l, Vt_l = np.linalg.svd(A, full_matrices=False)
    assert np.allclose(s, s_l[:3], rtol=1e-8)
    assert np.allclose(np.abs(Vt @ Vt_l[:3].T), np.eye(3), atol=1e-6)
    assert np.allclose(np.abs(U.T @ U_l[:, :3]), np.eye(3), atol=1e-6)


def test_rank_for_energy():
    s = np.array([3.0, 2.0, 1.0])            # energies 9, 4, 1 of 14
    assert rank_for_energy(s, 0.6) == 1
    assert rank_for_energy(s, 13 / 14) == 2
    assert rank_for_energy(s, 1.0) == 3
    with pytest.raises(ValueError):
        rank_for_energy(s, 0.0)


def test_eig_route_errors():
    true, eig_err, lib_err = eig_route_errors()
    assert eig_err[true >= 1e-4].max() < 1e-8
    assert eig_err[true <= 1e-10].min() > 0.5           # no correct digit left
    assert lib_err.max() < 1e-4
    assert lib_err[-1] < eig_err[-1] * 1e-3


def test_symmetric_singular_values_are_absolute_eigenvalues():
    from svd_scratch import evd_svd_relations
    r = np.random.default_rng(31)
    for n in (2, 4, 6):
        M = r.normal(size=(n, n))
        assert evd_svd_relations(M + M.T)["sigma == |lambda|"]


def test_spd_matrix_has_identical_evd_and_svd():
    from svd_scratch import evd_svd_relations
    r = np.random.default_rng(32)
    M = r.normal(size=(5, 5))
    P = M @ M.T + np.eye(5)
    rel = evd_svd_relations(P)
    assert rel["sigma == |lambda|"] and rel["U == V up to signs"]
    U, s, Vt = np.linalg.svd(P)
    w, Q = np.linalg.eigh(P)
    assert np.allclose(s, w[::-1]) and np.allclose(np.abs(U.T @ Q[:, ::-1]), np.eye(5), atol=1e-8)


def test_rotation_is_normal_but_not_symmetric_and_shear_is_not_normal():
    from svd_scratch import is_normal
    th = 0.7
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    assert is_normal(rot) and not np.allclose(rot, rot.T)
    assert np.allclose(np.linalg.svd(rot)[1], 1.0)
    assert np.allclose(np.sort(np.abs(np.linalg.eigvals(rot))), 1.0)
    assert not is_normal(np.array([[1.0, 1.0], [0.0, 1.0]]))
    r = np.random.default_rng(3)
    M = r.normal(size=(4, 4))
    assert is_normal(M + M.T) and not is_normal(M)


def test_ratings_matrix_second_pattern_separates_genres():
    R = np.array([[5, 5, 4, 1, 1], [4, 5, 5, 1, 2], [5, 4, 5, 2, 1], [1, 2, 1, 5, 5], [1, 1, 2, 4, 5], [3, 3, 3, 3, 3]], dtype=float)
    U, s, Vt = np.linalg.svd(R, full_matrices=False)
    assert (s[:2] ** 2).sum() / (s**2).sum() > 0.98
    assert np.all(np.sign(Vt[0]) == np.sign(Vt[0, 0]))
    v2 = Vt[1] * np.sign(Vt[1, 0])
    assert np.all(v2[:3] > 0) and np.all(v2[3:] < 0)
