import math

import numpy as np
import pytest

from ann_indexes import HyperplaneLSH, ProductQuantizer, SmallWorldIndex, beam_search, collision_probability, knn_graph
from vector_search import brute_force_search, make_clustered_data, recall_at_k

BASE = make_clustered_data(n=1500, dim=32, n_clusters=20, noise=1.0, seed=0)
QUERIES = make_clustered_data(n=40, dim=32, n_clusters=20, noise=1.0, seed=1, centre_seed=0)
EXACT = brute_force_search(QUERIES, BASE, k=10)


def test_lsh_collision_probability_matches_monte_carlo():
    rng = np.random.default_rng(0)
    for theta in (0.4, 1.2, 2.5):
        a = np.zeros(16); a[0] = 1
        b = np.zeros(16); b[0], b[1] = math.cos(theta), math.sin(theta)
        planes = rng.normal(size=(60000, 16))
        sim = np.mean(np.sign(planes @ a) == np.sign(planes @ b))
        assert sim == pytest.approx(collision_probability(theta), abs=0.01)


def test_lsh_finds_a_stored_vector_and_scans_a_fraction():
    lsh = HyperplaneLSH(32, bits=6, tables=6).build(BASE)
    ids, scanned = lsh.search(BASE[7], 1)
    assert ids[0] == 7 and scanned < len(BASE)


def test_more_tables_raise_lsh_recall():
    def rec(tables):
        lsh = HyperplaneLSH(32, bits=8, tables=tables).build(BASE)
        return recall_at_k([lsh.search(q, 10)[0] for q in QUERIES], EXACT)
    assert rec(12) > rec(2)


def test_knn_graph_excludes_self_and_is_correct():
    g = knn_graph(BASE[:200], 5, block=64)
    assert g.shape == (200, 5) and all(i not in row for i, row in enumerate(g))
    sc = BASE[:200] @ BASE[:200].T
    np.fill_diagonal(sc, -np.inf)
    assert set(g[3]) == set(np.argsort(-sc[3])[:5])


@pytest.mark.parametrize("upper", [0.0, 0.1])
def test_graph_search_reaches_high_recall_with_a_wide_beam(upper):
    sw = SmallWorldIndex(m=10, upper_fraction=upper).build(BASE)
    res = [sw.search(q, 10, ef=150) for q in QUERIES]
    assert recall_at_k([r[0] for r in res], EXACT) > 0.75
    assert np.mean([r[1] for r in res]) < 0.6 * len(BASE)


def test_wider_beam_does_not_lower_recall_and_scores_more():
    g = knn_graph(BASE, 10)
    def run(ef):
        res = [beam_search(BASE, g, q, [0], ef) for q in QUERIES]
        return recall_at_k([[i for _, i in r[0][:10]] for r in res], EXACT), np.mean([r[1] for r in res])
    (r1, c1), (r2, c2) = run(10), run(60)
    assert r2 >= r1 and c2 > c1


def test_pq_lookup_scores_equal_inner_product_with_reconstruction():
    pq = ProductQuantizer(m=4, ks=32).fit(BASE)
    codes = pq.encode(BASE)
    q = QUERIES[0]
    assert np.allclose(pq.scores(q, codes), pq.decode(codes) @ q)
    assert pq.bytes_per_vector() == 4 and codes.dtype == np.uint8


def test_pq_reconstruction_error_shrinks_with_more_centroids():
    err = {}
    for ks in (4, 64):
        pq = ProductQuantizer(m=4, ks=ks).fit(BASE)
        err[ks] = np.mean(np.sum((pq.decode(pq.encode(BASE)) - BASE) ** 2, axis=1))
    assert err[64] < err[4] < 1.0
