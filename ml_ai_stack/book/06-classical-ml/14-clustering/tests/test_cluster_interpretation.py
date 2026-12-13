import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from cluster_interpretation import gower_matrix, make_mixed_groups, profile_clusters, tiny_clusters


def test_profile_centers_in_original_units_equal_raw_means():
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.normal(50, 10, 300), rng.normal(0.5, 0.1, 300), rng.exponential(3, 300)])
    sc = StandardScaler().fit(X)
    km = KMeans(4, n_init=5, random_state=0).fit(sc.transform(X))
    prof = profile_clusters(X, km.labels_, km.cluster_centers_, sc)
    assert np.allclose(prof["centers"], prof["raw_means"])
    assert prof["sizes"].sum() == 300 and np.isclose(prof["share"].sum(), 1)


def test_scaled_centers_are_not_raw_means():
    X = np.random.default_rng(1).normal(100, 20, (100, 2))
    sc = StandardScaler().fit(X)
    km = KMeans(2, n_init=3, random_state=0).fit(sc.transform(X))
    assert not np.allclose(km.cluster_centers_, profile_clusters(X, km.labels_)["raw_means"])


def test_tiny_clusters_flagged():
    assert list(tiny_clusters([480, 500, 5, 15], 0.01)) == [2]


def test_gower_properties():
    num, cat, _, _ = make_mixed_groups(80, 0)
    D = gower_matrix(num, cat)
    assert np.allclose(D, D.T) and np.allclose(np.diag(D), 0)
    assert D.min() >= 0 and D.max() <= 1 + 1e-12


def test_gower_hand_computed_pair():
    num = np.array([[1.0], [3.0], [5.0]])         # range 4
    cat = np.array([["a", "x"], ["a", "y"], ["b", "y"]])
    D = gower_matrix(num, cat)
    assert np.isclose(D[0, 1], (0.5 + 0 + 1) / 3)  # |1-3|/4, same first cat, second differs
    assert np.isclose(D[0, 2], (1.0 + 1 + 1) / 3)
    assert np.isclose(D[1, 2], (0.5 + 1 + 0) / 3)


def test_gower_weights():
    num = np.array([[0.0], [4.0]])
    cat = np.array([[0], [0]])
    assert np.isclose(gower_matrix(num, cat, [3, 1])[0, 1], 0.75)
    assert np.isclose(gower_matrix(num, cat, [1, 3])[0, 1], 0.25)


def _ari_pair(seed):
    num, cat, g, L = make_mixed_groups(300, seed)
    w = np.r_[np.ones(3), np.full(3, 1 / 3)]          # the three copies count as one fact
    lab = fcluster(linkage(squareform(gower_matrix(num, cat, w), checks=False), "average"), 3, "maxclust")
    Z = StandardScaler().fit_transform(np.column_stack([num, OneHotEncoder(sparse_output=False).fit_transform(cat)]))
    km = KMeans(3, n_init=10, random_state=0).fit(Z).labels_
    return adjusted_rand_score(g, lab), adjusted_rand_score(g, km), adjusted_rand_score(L, km)


def test_weighted_gower_beats_kmeans_on_one_hot_with_a_dominant_binary_fact():
    res = np.array([_ari_pair(s) for s in range(6)])
    assert res[:, 0].mean() > res[:, 1].mean() + 0.2
    assert res[:, 2].mean() > res[:, 1].mean() + 0.3      # k-means followed the hidden bit, not the groups
