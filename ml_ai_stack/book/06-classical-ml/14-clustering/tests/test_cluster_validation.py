import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ari

from cluster_validation import (adjacent_leaf_heights, inversions, make_expression, make_profiles,
                                make_segments, pc_scores, triangle_blobs, subsample_stability)


def test_adjacent_leaves_can_fuse_high():
    Z = linkage(np.array([0, 1, 6, 7, 20.])[:, None], "average")
    order, heights = adjacent_leaf_heights(Z)
    assert sorted(order) == [0, 1, 2, 3, 4]
    assert heights.max() > 5 and heights.min() <= 1.0 + 1e-9    # neighbours with very different fusion heights


def test_centroid_linkage_inverts_on_crafted_triangle():
    P = np.array([[0, 0], [2, 0], [1, 1.8]], float)
    Z = linkage(P, "centroid")
    assert Z[1, 2] < Z[0, 2]
    assert inversions(Z).tolist() == [1]
    assert inversions(linkage(P, "average")).size == 0         # average linkage is monotone


def test_correlation_distance_groups_by_shape():
    X, shape, volume = make_profiles(np.random.default_rng(0))
    lab_c = fcluster(linkage(pdist(X, "correlation"), "average"), 2, "maxclust")
    lab_e = fcluster(linkage(pdist(X, "euclidean"), "average"), 2, "maxclust")
    assert ari(shape, lab_c) == 1.0
    assert ari(shape, lab_e) < 0.5


def test_scaling_recovers_the_segments():
    X, seg = make_segments(np.random.default_rng(1))
    Z = (X - X.mean(axis=0)) / X.std(axis=0)
    raw = ari(seg, fcluster(linkage(X, "ward"), 2, "maxclust"))
    scaled = ari(seg, fcluster(linkage(Z, "ward"), 2, "maxclust"))
    assert scaled > 0.4 and raw < 0.1


def test_stability_peaks_at_true_k():
    X = triangle_blobs(np.random.default_rng(2))
    stab = {k: subsample_stability(X, k, np.random.default_rng(3), n_sub=15) for k in range(2, 7)}
    assert max(stab, key=stab.get) == 3 and stab[3] > 0.95


def test_pcs_match_raw_on_clean_data():
    X, g = make_expression(np.random.default_rng(5), shift=2.5)
    raw = fcluster(linkage(X, "ward"), 3, "maxclust")
    pcs = KMeans(3, n_init=10, random_state=0).fit_predict(pc_scores(X, 5))
    assert ari(raw, pcs) > 0.8 and ari(g, pcs) > 0.8
