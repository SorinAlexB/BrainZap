import networkx as nx
import numpy as np
import pytest

from markov_chains import (absorbing, is_reversible, lazy, mixing_curve, n_step, pagerank, poisson_process,
                           random_walk, simulate_chain, spectral_gap, stationary_eig, stationary_solve)

P = np.array([[0.90, 0.08, 0.02], [0.30, 0.60, 0.10], [0.20, 0.30, 0.50]])


def test_validation_and_stationary():
    with pytest.raises(ValueError):
        n_step(np.array([[0.5, 0.4], [0.5, 0.5]]), 2)
    pi = stationary_solve(P)
    assert pi @ P == pytest.approx(pi) and stationary_eig(P) == pytest.approx(pi, abs=1e-8)
    assert n_step(P, 50)[2] == pytest.approx(pi, abs=1e-6)
    x = simulate_chain(P, 0, 100000, seed=1)
    assert np.bincount(x) / len(x) == pytest.approx(pi, abs=0.02)


def test_detailed_balance():
    A = np.array([[0, 1, 1], [1, 0, 0], [1, 0, 0]])
    W = random_walk(A)
    pi = stationary_solve(W)
    assert pi == pytest.approx(A.sum(1) / A.sum()) and is_reversible(W, pi)
    C = np.array([[0, 0.8, 0.2], [0.2, 0, 0.8], [0.8, 0.2, 0]])
    assert not is_reversible(C, stationary_solve(C))


def test_mixing_and_periodicity():
    cyc = np.roll(np.eye(4), 1, axis=1)
    assert abs(spectral_gap(cyc)) < 1e-9 and mixing_curve(cyc, 0, 20)[-1] > 0.5
    assert mixing_curve(lazy(cyc), 0, 60)[-1] < 0.01
    assert mixing_curve(P, 0, 20)[-1] < 1e-3


def test_absorbing_matches_first_step():
    # gambler's ruin with 3 transient states, fair coin
    G = np.zeros((5, 5))
    G[0, 0] = G[4, 4] = 1
    for i in range(1, 4):
        G[i, i - 1] = G[i, i + 1] = 0.5
    t, B, trans = absorbing(G, [0, 4])
    assert trans == [1, 2, 3] and t == pytest.approx([3, 4, 3]) and B[:, 1] == pytest.approx([0.25, 0.5, 0.75])


def test_pagerank_and_poisson():
    L = np.zeros((4, 4))
    edges = [(0, 1), (1, 2), (2, 0), (3, 2)]
    for i, j in edges:
        L[i, j] = 1
    G = nx.DiGraph(edges)
    pr = nx.pagerank(G, alpha=0.85)
    assert pagerank(L) == pytest.approx([pr[i] for i in range(4)], abs=1e-4)
    a = poisson_process(2.0, 5000, seed=2)
    assert len(a) / 5000 == pytest.approx(2.0, rel=0.03)
