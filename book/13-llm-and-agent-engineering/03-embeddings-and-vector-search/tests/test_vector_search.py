import numpy as np
import pytest

from vector_search import (CORPUS, TOPICS, CooccurrenceEmbedder, IVFIndex, TfidfEmbedder,
                           brute_force_search, kmeans, l2_normalize, make_clustered_data,
                           make_training_corpus, recall_at_k, tokenize)
from vector_search_solutions import (build_knn_graph, build_nsw_graph, cosine, graph_recall,
                                     idf_by_hand, ivf_curve, rank_by, smallest_nprobe)


@pytest.fixture(scope="module")
def data():
    base = make_clustered_data(5000, 32, 40, 1.0, 0)
    queries = make_clustered_data(50, 32, 40, 1.0, 1, centre_seed=0)
    return base, queries, brute_force_search(queries, base, 10)


def test_tokenize_matches_sklearn_pattern():
    assert tokenize("A cat's 2 toys, I think!") == ["cat", "toys", "think"]


def test_tfidf_matches_sklearn():
    from sklearn.feature_extraction.text import TfidfVectorizer
    ours = TfidfEmbedder().fit(CORPUS)
    sk = TfidfVectorizer().fit(CORPUS)
    assert list(ours.vocab) == list(sk.get_feature_names_out())
    np.testing.assert_allclose(ours.idf, sk.idf_)
    texts = ["the planet and the moon", "unknown words only", "bread bread oven"]
    np.testing.assert_allclose(ours.transform(texts), sk.transform(texts).toarray(), atol=1e-12)


def test_l2_normalize_and_zero_rows():
    X = l2_normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    np.testing.assert_allclose(X, [[0.6, 0.8], [0.0, 0.0]])


def test_cooccurrence_embedder_separates_topics():
    emb = CooccurrenceEmbedder(dim=16).fit(make_training_corpus(400, seed=0))
    D = emb.transform(CORPUS)
    S = D @ D.T
    np.fill_diagonal(S, -np.inf)
    nn = S.argmax(1)
    assert np.mean([TOPICS[i] == TOPICS[j] for i, j in enumerate(nn)]) == 1.0
    assert np.allclose(emb.transform(["zzz qqq"]), 0)
    with pytest.raises(RuntimeError):
        CooccurrenceEmbedder().transform(["x"])


def test_brute_force_matches_sklearn(data):
    from sklearn.neighbors import NearestNeighbors
    base, queries, exact = data
    _, ids = NearestNeighbors(n_neighbors=10, algorithm="brute", metric="cosine").fit(base).kneighbors(queries)
    assert recall_at_k(ids, exact) == 1.0


def test_kmeans_decreases_inertia():
    X = make_clustered_data(1000, 8, 5, 0.5, 3)
    def inertia(c, lab):
        return ((X - c[lab]) ** 2).sum()
    c1, l1 = kmeans(X, 5, iters=1, seed=0)
    c2, l2 = kmeans(X, 5, iters=20, seed=0)
    assert inertia(c2, l2) <= inertia(c1, l1) + 1e-9


def test_ivf_full_probe_is_exact_and_recall_grows(data):
    base, queries, exact = data
    ivf = IVFIndex(nlist=32, seed=0).build(base)
    assert sum(len(l) for l in ivf.lists) == len(base)
    full = [ivf.search(q, 10, nprobe=32) for q in queries]
    assert recall_at_k([r[0] for r in full], exact) == 1.0 and all(r[1] == len(base) for r in full)
    recalls = [recall_at_k([ivf.search(q, 10, p)[0] for q in queries], exact) for p in (1, 4, 16)]
    assert recalls == sorted(recalls) and recalls[0] < 1.0


def test_recall_at_k_ragged_and_errors():
    assert recall_at_k([np.array([1, 2]), np.array([3])], np.array([[1, 2], [4, 3]])) == 0.75
    with pytest.raises(ValueError):
        recall_at_k([np.array([1])], np.array([[1], [2]]))


def test_metrics_agree_on_unit_vectors_and_differ_otherwise():
    rng = np.random.default_rng(0)
    base = l2_normalize(rng.normal(size=(50, 8)))
    q = l2_normalize(rng.normal(size=8))
    assert rank_by(q, base, "dot") == rank_by(q, base, "cosine") == rank_by(q, base, "l2")
    a, b = rng.normal(size=8), rng.normal(size=8)
    assert cosine(a, b) == pytest.approx(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
    worst = rank_by(q, base, "cosine")[-1]
    scaled = base.copy()
    scaled[rank_by(q, base, "cosine")[1]] *= 10
    assert rank_by(q, scaled, "cosine") == rank_by(q, base, "cosine")
    assert rank_by(q, scaled, "dot")[0] != rank_by(q, base, "dot")[0]
    assert cosine(np.zeros(3), np.ones(3)) == 0.0 and worst in range(50)


def test_idf_by_hand():
    emb = TfidfEmbedder().fit(CORPUS)
    assert idf_by_hand(24, 1) == pytest.approx(np.log(12.5) + 1)
    assert emb.idf.min() >= 1.0
    assert emb.idf[emb.vocab["planet"]] == pytest.approx(idf_by_hand(24, 1))


def test_ivf_curve_and_smallest_nprobe(data):
    base, queries, exact = data
    ivf = IVFIndex(nlist=32, seed=0).build(base)
    rows = ivf_curve(ivf, queries, exact, [1, 32])
    assert rows[-1]["recall"] == 1.0 and rows[-1]["scanned"] == 1.0
    p = smallest_nprobe(ivf, queries, exact, 0.9)
    assert p is not None and recall_at_k([ivf.search(q, 10, p)[0] for q in queries], exact) >= 0.9


def test_graph_indexes():
    base = make_clustered_data(1000, 16, 10, 1.0, 0)
    queries = make_clustered_data(40, 16, 10, 1.0, 1, centre_seed=0)
    g = build_nsw_graph(base, 8)
    assert all(len(set(nb)) == len(nb) and i not in nb for i, nb in enumerate(g))
    assert all(i in g[j] for i, nb in enumerate(g) for j in nb)          # links go both ways
    knn_rec, _ = graph_recall(base, queries, 10, 8, 50, kind="knn")
    nsw_rec, frac = graph_recall(base, queries, 10, 8, 50, kind="nsw")
    assert nsw_rec > knn_rec and nsw_rec > 0.7 and frac < 1.0
    assert len(build_knn_graph(base, 4)[0]) == 4


def test_queries_share_the_base_cluster_centres():
    base = make_clustered_data(2000, 32, 10, 0.5, 0)
    same = make_clustered_data(100, 32, 10, 0.5, 1, centre_seed=0)
    other = make_clustered_data(100, 32, 10, 0.5, 1)
    assert (same @ base.T).max(axis=1).mean() > (other @ base.T).max(axis=1).mean() + 0.2
    np.testing.assert_allclose(make_clustered_data(50, 8, 4, 0.5, 2), make_clustered_data(50, 8, 4, 0.5, 2, centre_seed=2))
