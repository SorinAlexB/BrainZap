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


# ---------- faster k-means, segmentation, semi-supervised, spectral ----------

def _blobs(n=1500, centers=8, seed=0):
    from sklearn.datasets import make_blobs
    return make_blobs(n, n_features=6, centers=centers, cluster_std=2.0, random_state=seed)[0]


def test_minibatch_inertia_within_three_percent_of_lloyd():
    from kmeans_fast import minibatch_kmeans
    X = _blobs(8000, 10)
    init = kmeans_plusplus_init(X, 10, np.random.default_rng(0))
    J_lloyd = lloyd(X, init)[2]
    J_mb = minibatch_kmeans(X, init, batch_size=512, n_steps=60)[2]
    assert J_lloyd <= J_mb <= 1.03 * J_lloyd


def test_minibatch_step_is_a_running_mean():
    from kmeans_fast import minibatch_kmeans
    # one center, one point per batch: after t steps the center is the mean of all points drawn
    X = np.array([[0.0], [10.0]])
    c, _, _ = minibatch_kmeans(X, np.array([[5.0]]), batch_size=1, n_steps=50, seed=3)
    rng = np.random.default_rng(3)
    pts = [X[rng.integers(0, 2, 1)][0] for _ in range(50)]
    assert np.isclose(c[0, 0], np.mean([p[0] for p in pts]))


def test_elkan_equals_lloyd_and_skips_distances():
    from kmeans_fast import elkan, lloyd_counting
    X = _blobs(1200, 8, seed=1)
    init = kmeans_plusplus_init(X, 8, np.random.default_rng(1))
    c1, l1, n1, it1 = lloyd_counting(X, init)
    c2, l2, n2, it2 = elkan(X, init)
    assert np.array_equal(l1, l2) and it1 == it2
    assert np.allclose(c1, c2, atol=1e-9)
    assert n2 < 0.4 * n1


def test_quantization_error_falls_with_k_and_palette_size_is_k():
    from cluster_semisup import make_toy_image, quantize_colors
    img = make_toy_image()
    errs = []
    for k in (2, 4, 8):
        out, e = quantize_colors(img, k)
        assert len(np.unique(out.reshape(-1, 3), axis=0)) <= k
        errs.append(e)
    assert errs[0] > errs[1] > errs[2]


def test_representative_labelling_beats_random_labelling():
    from sklearn.datasets import load_digits
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from cluster_semisup import closest_fraction, representative_indices
    X, y = load_digits(return_X_y=True)
    X = X / 16
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0)
    rep_acc, rnd_acc = [], []
    for seed in range(5):
        km = KMeans(50, n_init=2, random_state=seed).fit(X_tr)
        rep = representative_indices(X_tr, km.cluster_centers_)
        idx = np.random.default_rng(seed).choice(len(X_tr), 50, replace=False)
        rep_acc.append(LogisticRegression(max_iter=2000).fit(X_tr[rep], y_tr[rep]).score(X_te, y_te))
        rnd_acc.append(LogisticRegression(max_iter=2000).fit(X_tr[idx], y_tr[idx]).score(X_te, y_te))
    assert np.mean(rep_acc) > np.mean(rnd_acc) + 0.05
    keep = closest_fraction(X_tr, km.labels_, km.cluster_centers_, 0.2)
    assert 0.15 < keep.mean() < 0.35


def test_least_confident_picks_lowest_top_probability():
    from cluster_semisup import least_confident
    P = np.array([[0.9, 0.1], [0.55, 0.45], [0.6, 0.4], [0.5, 0.5]])
    assert list(least_confident(P, 2)) == [3, 1]


def test_spectral_matches_sklearn_on_two_moons():
    from sklearn.cluster import SpectralClustering
    from sklearn.datasets import make_moons
    from clustering_scratch import spectral_clustering
    X, y = make_moons(300, noise=0.06, random_state=0)
    ours = spectral_clustering(X, 2, gamma=30)
    lib = SpectralClustering(2, affinity="rbf", gamma=30, random_state=0).fit_predict(X)
    assert adjusted_rand_score(ours, lib) == 1.0
    assert adjusted_rand_score(ours, y) == 1.0
    assert adjusted_rand_score(KMeans(2, n_init=10, random_state=0).fit_predict(X), y) < 0.5
