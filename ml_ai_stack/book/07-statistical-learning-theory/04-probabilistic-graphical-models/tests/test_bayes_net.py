import itertools

import networkx as nx
import numpy as np
import pytest

from bayes_net import BayesNet, Factor, random_network, sprinkler_network
from pgm_solutions import (berkson_network, ising_partition, ising_prob_first_up,
                           markov_blanket, max_factor_size, n_parameters, star_network,
                           talent_given)


def test_joint_sums_to_one_and_matches_hand_value():
    bn = sprinkler_network()
    assert bn.joint_table().sum() == pytest.approx(1.0)
    assert bn.joint_prob({"Cloudy": 1, "Sprinkler": 0, "Rain": 1, "WetGrass": 1}) == pytest.approx(0.4 * 0.9 * 0.7 * 0.85)


def test_hand_computed_posteriors():
    bn = sprinkler_network()
    # P(Rain) = 0.6 * 0.2 + 0.4 * 0.7
    assert bn.query_enumeration(["Rain"], {})[1] == pytest.approx(0.40)
    # P(S | R=1) = sum_c P(S|c) P(c|R=1), P(c=1|R=1) = 0.28 / 0.40 = 0.7
    assert bn.query_enumeration(["Sprinkler"], {"Rain": 1})[1] == pytest.approx(0.3 * 0.5 + 0.7 * 0.1)
    # explaining away
    s_w = bn.query_enumeration(["Sprinkler"], {"WetGrass": 1})[1]
    s_wr = bn.query_enumeration(["Sprinkler"], {"WetGrass": 1, "Rain": 1})[1]
    assert s_wr < s_w


def test_variable_elimination_equals_enumeration_on_random_networks():
    rng = np.random.default_rng(0)
    for _ in range(10):
        bn = random_network(7, 3, rng)
        q = [bn.variables[-1], bn.variables[2]]
        ev = {bn.variables[0]: 1}
        np.testing.assert_allclose(bn.variable_elimination(q, ev), bn.query_enumeration(q, ev), atol=1e-12)
        order = [v for v in bn.variables if v not in q and v not in ev][::-1]
        np.testing.assert_allclose(bn.variable_elimination(q, ev, order), bn.query_enumeration(q, ev), atol=1e-12)


def test_d_separation_matches_networkx_and_implies_independence():
    rng = np.random.default_rng(1)
    bn = random_network(6, 3, rng, max_card=2)
    G = nx.DiGraph([(p, v) for v in bn.variables for p in bn.parents[v]])
    G.add_nodes_from(bn.variables)
    J = bn.joint_table()
    for x, y in itertools.combinations(range(6), 2):
        rest = [i for i in range(6) if i not in (x, y)]
        for k in range(3):
            for z in itertools.combinations(rest, k):
                names = [bn.variables[i] for i in z]
                sep = bn.d_separated({bn.variables[x]}, {bn.variables[y]}, set(names))
                assert sep == nx.is_d_separator(G, {bn.variables[x]}, {bn.variables[y]}, set(names))
                if sep:
                    keep = sorted((x, y) + z)
                    m = J.sum(axis=tuple(i for i in range(6) if i not in keep))
                    m = np.moveaxis(m, [keep.index(x), keep.index(y)], [0, 1])
                    pz = m.sum(axis=(0, 1), keepdims=True)
                    assert np.allclose(m * pz, m.sum(1, keepdims=True) * m.sum(0, keepdims=True))


def test_ancestral_sampling_frequencies():
    bn = sprinkler_network()
    s = bn.sample(200_000, np.random.default_rng(2))
    J = bn.joint_table()
    counts = np.zeros((2, 2, 2, 2))
    np.add.at(counts, (s["Cloudy"], s["Sprinkler"], s["Rain"], s["WetGrass"]), 1)
    np.testing.assert_allclose(counts / 200_000, J, atol=0.005)


def test_factor_operations_and_validation():
    f = Factor(["A", "B"], np.array([[1.0, 2.0], [3.0, 4.0]]))
    g = Factor(["B", "C"], np.array([[1.0, 0.0], [0.5, 0.5]]))
    h = f * g
    assert h.vars == ["A", "B", "C"]
    assert h.table[1, 1, 0] == pytest.approx(4.0 * 0.5)
    np.testing.assert_allclose(h.sum_out("B").table, f.table @ g.table)
    np.testing.assert_allclose(f.reduce({"A": 1}).table, [3.0, 4.0])
    bn = BayesNet()
    with pytest.raises(ValueError):
        bn.add("X", 2, ["Y"], [0.5, 0.5])
    with pytest.raises(ValueError):
        bn.add("X", 2, [], [0.5, 0.6])


def test_exercises_parameters_berkson_blanket():
    assert n_parameters(sprinkler_network()) == 9
    b = berkson_network()
    assert talent_given(b, {}) == pytest.approx(0.3)
    assert talent_given(b, {"Admitted": 1, "Athletic": 1}) < talent_given(b, {"Admitted": 1})
    rng = np.random.default_rng(3)
    for _ in range(3):
        bn = random_network(6, 2, rng, max_card=2)
        J = bn.joint_table()
        for i, v in enumerate(bn.variables):
            mb = markov_blanket(bn, v)
            full = J / J.sum(axis=i, keepdims=True)              # p(v | everything else)
            drop = tuple(j for j, u in enumerate(bn.variables) if u not in mb and u != v)
            Jm = J.sum(axis=drop, keepdims=True)
            blanket = Jm / Jm.sum(axis=i, keepdims=True)         # p(v | blanket), broadcast back
            np.testing.assert_allclose(full, np.broadcast_to(blanket, J.shape), atol=1e-12)


def test_exercises_elimination_order_and_ising():
    st = star_network(12)
    kids = [f"C{i}" for i in range(12)]
    assert max_factor_size(st, ["Hub"] + kids[:-1]) == 2**13
    assert max_factor_size(st, kids[:-1] + ["Hub"]) == 4
    assert ising_partition(2, 3, 0.0, 0.4) == pytest.approx((2 * np.cosh(0.4)) ** 6)
    assert ising_prob_first_up(2, 2, 0.0, 0.4) == pytest.approx(np.exp(0.4) / (2 * np.cosh(0.4)))
    assert ising_prob_first_up(2, 2, 0.7, 0.0) == pytest.approx(0.5)


def test_exercise_ising_3x3_and_naive_bayes_parameters():
    # independent computation: all 512 configurations as a bit matrix, edges by index slicing
    bits = ((np.arange(512)[:, None] >> np.arange(9)) & 1) * 2 - 1
    g = bits.reshape(-1, 3, 3)
    pair_sum = (g[:, :, :-1] * g[:, :, 1:]).sum(axis=(1, 2)) + (g[:, :-1, :] * g[:, 1:, :]).sum(axis=(1, 2))
    w = np.exp(0.5 * pair_sum + 0.1 * bits.sum(axis=1))
    expected = w[g[:, 0, 0] == 1].sum() / w.sum()
    assert ising_prob_first_up(3, 3, 0.5, 0.1) == pytest.approx(expected)
    assert expected > np.exp(0.1) / (2 * np.cosh(0.1))      # coupling pulls the corner up
    nb = BayesNet()
    nb.add("Class", 2, [], [0.5, 0.5])
    for i in range(20):
        nb.add(f"X{i}", 2, ["Class"], [[0.8, 0.2], [0.3, 0.7]])
    assert n_parameters(nb) == 41


def test_unrolled_plate_is_exchangeable_not_independent():
    th = np.array([0.2, 0.5, 0.8])
    net = BayesNet().add("theta", 3, [], [0.3, 0.4, 0.3])
    for n in range(1, 5):
        net.add(f"x{n}", 2, ["theta"], np.column_stack([1 - th, th]))
    assert not net.d_separated({"x1"}, {"x2"}, set())
    assert net.d_separated({"x1"}, {"x2"}, {"theta"})
    p12 = net.query_enumeration(["x1", "x2"], {})[1, 1]
    assert p12 == pytest.approx(0.3 * 0.04 + 0.4 * 0.25 + 0.3 * 0.64)
    assert p12 > net.query_enumeration(["x1"], {})[1] ** 2
    cond = net.query_enumeration(["x2"], {"theta": 2})[1]
    assert cond == pytest.approx(0.8)
