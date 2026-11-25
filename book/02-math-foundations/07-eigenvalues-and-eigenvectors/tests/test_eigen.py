import networkx as nx
import numpy as np
import pytest
import sympy as sp

from eigen_scratch import (eigenvalues_2x2, power_iteration, rayleigh_quotient,
                           stationary_distribution, top_k_symmetric)
from eigen_solutions import (hand_answers, hidden_norms, inverse_iteration, pagerank,
                             predicted_spectra, scale_to_spectral_radius)

rng = np.random.default_rng(2)


def sym_with_eigs(eigs, seed=0):
    Q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(len(eigs), len(eigs))))
    return Q @ np.diag(eigs) @ Q.T, Q


def test_eigenvalues_2x2_against_numpy_and_sympy():
    for _ in range(100):
        M = rng.normal(size=(2, 2))
        ours = sorted(eigenvalues_2x2(M), key=lambda z: (z.real, z.imag))
        ref = sorted(np.linalg.eigvals(M).astype(complex), key=lambda z: (z.real, z.imag))
        assert np.allclose(ours, ref)
    lam = sp.symbols("lam")
    assert sp.factor(sp.Matrix([[2, 1], [1, 2]]).charpoly(lam).as_expr()) == (lam - 3) * (lam - 1)


def test_trace_and_det_relations():
    for n in (2, 3, 5):
        M = rng.normal(size=(n, n))
        w = np.linalg.eigvals(M)
        assert np.isclose(w.sum(), np.trace(M))
        assert np.isclose(np.prod(w), np.linalg.det(M))


def test_power_iteration_symmetric_and_rate():
    B, Q = sym_with_eigs([10.0, 9.0, 1.0])
    lam, v, hist = power_iteration(B, max_iter=5000)
    assert lam == pytest.approx(10.0, rel=1e-10)
    assert abs(v @ Q[:, 0]) == pytest.approx(1.0, abs=1e-8)
    # Rayleigh-quotient error for symmetric matrices shrinks like (0.9)^2 per step
    errs = np.abs(np.array(hist[20:60]) - 10.0)
    ratio = (errs[-1] / errs[0]) ** (1 / (len(errs) - 1))
    assert ratio == pytest.approx(0.81, abs=0.01)


def test_power_iteration_negative_dominant_eigenvalue():
    B, Q = sym_with_eigs([-5.0, 2.0, 1.0], seed=1)
    lam, v, _ = power_iteration(B)
    assert lam == pytest.approx(-5.0)
    assert np.allclose(B @ v, lam * v, atol=1e-8)


def test_rayleigh_quotient_bounds():
    B, _ = sym_with_eigs([4.0, 1.0, -2.0])
    for _ in range(100):
        x = rng.normal(size=3)
        assert -2.0 - 1e-12 <= rayleigh_quotient(B, x) <= 4.0 + 1e-12


def test_top_k_symmetric_matches_eigh():
    B, _ = sym_with_eigs([7.0, 5.0, 2.0, 0.5], seed=3)
    vals, vecs = top_k_symmetric(B, 3, max_iter=5000)
    assert np.allclose(vals, [7.0, 5.0, 2.0], atol=1e-8)
    w, V = np.linalg.eigh(B)
    assert np.allclose(np.abs(vecs.T @ V[:, ::-1][:, :3]), np.eye(3), atol=1e-6)
    with pytest.raises(ValueError):
        top_k_symmetric(np.array([[1.0, 2.0], [0.0, 1.0]]), 1)


def test_stationary_distribution():
    P = np.array([[0.9, 0.1], [0.5, 0.5]])
    assert np.allclose(stationary_distribution(P), [5 / 6, 1 / 6])
    M = rng.random((5, 5))
    M /= M.sum(axis=1, keepdims=True)
    pi = stationary_distribution(M)
    w, V = np.linalg.eig(M.T)
    ref = np.real(V[:, np.argmin(np.abs(w - 1))])
    assert np.allclose(pi, ref / ref.sum())
    with pytest.raises(ValueError):
        stationary_distribution(np.array([[0.5, 0.6], [0.5, 0.5]]))


def test_spectral_theorem_decomposition():
    S = rng.normal(size=(4, 4))
    S = S + S.T
    w, Q = np.linalg.eigh(S)
    rebuilt = sum(w[i] * np.outer(Q[:, i], Q[:, i]) for i in range(4))
    assert np.allclose(rebuilt, S)
    X = rng.normal(size=(20, 4))
    assert np.all(np.linalg.eigvalsh(X.T @ X) >= -1e-10)          # PSD


def test_hand_answers():
    A = np.array([[4.0, 1.0], [2.0, 3.0]])
    h = hand_answers()
    for lam, v in zip(h["eigenvalues"], h["eigenvectors"]):
        assert np.allclose(A @ np.array(v), lam * np.array(v))
    assert sum(h["eigenvalues"]) == np.trace(A)
    assert h["orthogonal"] is False


def test_predicted_spectra():
    A = rng.normal(size=(4, 4))
    eigs = np.linalg.eigvals(A)
    pred = predicted_spectra(eigs, c=2.5, k=3)
    key = lambda z: (round(z.real, 8), round(z.imag, 8))
    for name, M in [("shift", A + 2.5 * np.eye(4)), ("power", np.linalg.matrix_power(A, 3)), ("inverse", np.linalg.inv(A))]:
        assert np.allclose(sorted(pred[name], key=key), sorted(np.linalg.eigvals(M).astype(complex), key=key), atol=1e-8)
    T = np.triu(rng.normal(size=(4, 4)))
    assert np.allclose(np.sort(np.linalg.eigvals(T).real), np.sort(np.diag(T)))


def test_inverse_iteration():
    B, Q = sym_with_eigs([10.0, 9.0, 4.0, 1.0], seed=4)
    for sigma, target in [(3.6, 4.0), (0.0, 1.0), (9.4, 9.0)]:
        lam, v = inverse_iteration(B, sigma)
        assert lam == pytest.approx(target, abs=1e-9)
        assert np.allclose(B @ v, lam * v, atol=1e-7)


def test_rnn_norms_follow_spectral_radius():
    W = rng.normal(size=(6, 6))
    W = (W + W.T) / 2
    h0 = rng.normal(size=6)
    T = 60
    for rho in (0.9, 1.0, 1.1):
        Ws = scale_to_spectral_radius(W, rho)
        assert np.max(np.abs(np.linalg.eigvalsh(Ws))) == pytest.approx(rho, rel=1e-8)
        norms = hidden_norms(Ws, h0, T)
        growth = (norms[T] / norms[T - 20]) ** (1 / 20)
        assert growth == pytest.approx(rho, rel=0.02)


def test_pagerank_matches_networkx():
    edges = [(0, 1), (0, 2), (1, 2), (2, 0), (3, 2), (4, 0), (4, 3)]  # node 5 has no out-links
    n = 6
    ours = pagerank(edges, n, d=0.85)
    G = nx.DiGraph()
    G.add_nodes_from(range(n))
    G.add_edges_from(edges)
    ref = nx.pagerank(G, alpha=0.85, tol=1e-12)
    assert np.allclose(ours, [ref[i] for i in range(n)], atol=1e-8)
    assert ours.sum() == pytest.approx(1.0)
