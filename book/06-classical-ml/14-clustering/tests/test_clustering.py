import numpy as np
import pytest
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score, silhouette_samples as sk_sil
from sklearn.neighbors import NearestNeighbors

from clustering_scratch import (agglomerative, dbscan, inertia, kmeans, kmeans_plusplus_init, lloyd,
                                silhouette_samples, silhouette_score)
from clustering_solutions import cut_tree, k_distance, kmeans_stability, lloyd_history


@pytest.fixture(scope="module")
def blobs():
    X, y = make_blobs(n_samples=150, centers=3, cluster_std=1.0, random_state=42)
    return X, y


def test_lloyd_matches_sklearn_kmeans(blobs):
    X, _ = blobs
    init = kmeans_plusplus_init(X, 3, np.random.default_rng(1))
    c, lab, J, _ = lloyd(X, init)
    sk = KMeans(n_clusters=3, init=init, n_init=1, tol=0.0).fit(X)
    np.testing.assert_allclose(c, sk.cluster_centers_, atol=1e-10)
    assert J == pytest.approx(sk.inertia_)
    assert np.array_equal(lab, sk.labels_)


def test_kmeans_plusplus_picks_data_points_and_spreads(blobs):
    X, _ = blobs
    c = kmeans_plusplus_init(X, 3, np.random.default_rng(0))
    assert all(any(np.allclose(ci, x) for x in X) for ci in c)
    # with three far-apart blobs, ++ almost always puts one center in each
    hits = 0
    for s in range(20):
        c = kmeans_plusplus_init(X, 3, np.random.default_rng(s))
        lab = np.argmin(((X[:, None] - c[None]) ** 2).sum(-1), axis=1)
        hits += adjusted_rand_score(blobs[1], lab) > 0.95
    assert hits >= 15


def test_kmeans_recovers_blobs_and_inertia_formula(blobs):
    X, y = blobs
    c, lab, J = kmeans(X, 3, n_init=5, seed=0)
    assert adjusted_rand_score(y, lab) > 0.99
    assert J == pytest.approx(sum(((X[lab == j] - X[lab == j].mean(0)) ** 2).sum() for j in range(3)))
    assert inertia(X, c, lab) == pytest.approx(J)


@pytest.mark.parametrize("link", ["single", "complete", "average", "ward"])
def test_agglomerative_matches_sklearn_and_scipy(link):
    X, _ = make_blobs(n_samples=60, centers=4, cluster_std=1.5, random_state=7)
    lab, merges = agglomerative(X, 4, link)
    sk = AgglomerativeClustering(n_clusters=4, linkage=link).fit_predict(X)
    assert adjusted_rand_score(lab, sk) == pytest.approx(1.0)
    Z = linkage(X, method=link)
    np.testing.assert_allclose([m[2] for m in merges], Z[:, 2], atol=1e-9)
    assert merges[-1][3] == 60


def test_agglomerative_bad_linkage():
    with pytest.raises(ValueError):
        agglomerative(np.zeros((3, 2)), 2, "centroid")


def test_dbscan_matches_sklearn():
    X, _ = make_moons(n_samples=200, noise=0.1, random_state=2)
    X = np.vstack([X, [[3.0, 3.0], [-3.0, 2.0]]])
    for eps, ms in [(0.15, 5), (0.25, 4), (0.1, 3)]:
        ours = dbscan(X, eps, ms)
        sk = DBSCAN(eps=eps, min_samples=ms).fit_predict(X)
        assert np.array_equal(ours == -1, sk == -1)
        assert adjusted_rand_score(ours, sk) == pytest.approx(1.0)
    assert dbscan(X, 0.15, 5)[-1] == -1


def test_silhouette_matches_sklearn(blobs):
    X, y = blobs
    np.testing.assert_allclose(silhouette_samples(X, y), sk_sil(X, y), atol=1e-7)
    with pytest.raises(ValueError):
        silhouette_score(X, np.zeros(len(X)))


def test_silhouette_hand_example():
    X = np.array([[0.0], [1.0], [4.0], [5.0]])
    s = silhouette_samples(X, np.array([0, 0, 1, 1]))
    np.testing.assert_allclose(s, [3.5 / 4.5, 2.5 / 3.5, 2.5 / 3.5, 3.5 / 4.5])
    assert silhouette_score(X, np.array([0, 1, 1, 1])) < silhouette_score(X, np.array([0, 0, 1, 1]))


def test_lloyd_history_never_increases(blobs):
    X, _ = blobs
    rng = np.random.default_rng(3)
    for _ in range(5):
        init = X[rng.choice(len(X), 4, replace=False)]
        h = lloyd_history(X, init)
        assert all(b <= a + 1e-9 for a, b in zip(h, h[1:]))


def test_k_distance_matches_nearest_neighbors(blobs):
    X, _ = blobs
    ours = k_distance(X, 5)
    dist, _ = NearestNeighbors(n_neighbors=5).fit(X).kneighbors(X)
    np.testing.assert_allclose(ours, np.sort(dist[:, -1]), atol=1e-9)
    assert np.all(np.diff(ours) >= 0)


def test_stability_high_for_true_k_lower_for_wrong_k(blobs):
    X, _ = blobs
    assert kmeans_stability(X, 3, n_boot=5) > 0.95
    assert kmeans_stability(X, 3, n_boot=5) > kmeans_stability(X, 7, n_boot=5)


def test_cut_tree_matches_fcluster():
    X, _ = make_blobs(n_samples=50, centers=3, random_state=5)
    _, merges = agglomerative(X, 3, "average")
    Z = linkage(X, method="average")
    for h in [0.5, 1.5, 3.0, 100.0]:
        ours = cut_tree(merges, len(X), h)
        ref = fcluster(Z, h, criterion="distance")
        assert adjusted_rand_score(ours, ref) == pytest.approx(1.0)
    assert len(set(cut_tree(merges, len(X), 1e9))) == 1
    assert len(set(cut_tree(merges, len(X), -1.0))) == len(X)
