import numpy as np
import pytest
from scipy.sparse.csgraph import shortest_path
from sklearn.datasets import load_digits, make_swiss_roll
from sklearn.decomposition import PCA
from sklearn.manifold import Isomap, trustworthiness
from sklearn.manifold._t_sne import _joint_probabilities
from sklearn.neighbors import kneighbors_graph

from isomap_scratch import classical_mds, floyd_warshall, isomap, knn_graph, spearman
from manifold_solutions import (min_row_sum_ratio, perplexity, smallest_connected_k,
                                triangle_mds, umap_fuzzy_graph)
from tsne_scratch import (conditional_probabilities, joint_probabilities, kl_divergence,
                          kl_gradient, knn_preservation, pca_2d, q_matrix, sq_dists, tsne)


@pytest.fixture(scope="module")
def roll():
    return make_swiss_roll(300, random_state=0)


def test_sq_dists_matches_definition():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(8, 3))
    ref = ((X[:, None] - X[None]) ** 2).sum(-1)
    assert np.allclose(sq_dists(X), ref)
    assert np.all(np.diag(sq_dists(X)) == 0)


@pytest.mark.parametrize("perp", [2.0, 5.0, 12.0])
def test_conditional_probabilities_hit_the_perplexity(perp):
    rng = np.random.default_rng(1)
    X = np.vstack([rng.normal(0, 0.1, (20, 2)), rng.normal(5, 2.0, (20, 2))])
    P, sigma = conditional_probabilities(sq_dists(X), perp, return_sigma=True)
    assert np.allclose(P.sum(axis=1), 1.0)
    assert np.all(np.diag(P) == 0)
    assert np.allclose([perplexity(row) for row in P], perp, atol=1e-3)
    assert sigma[:20].mean() < sigma[20:].mean()      # dense group, narrower kernel


def test_joint_probabilities_match_sklearn():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(40, 6))
    ours = joint_probabilities(X, 8.0)
    D = sq_dists(X)
    sk = _joint_probabilities(D.astype(np.float32), 8.0, 0)
    from scipy.spatial.distance import squareform
    assert np.allclose(squareform(sk), ours, atol=1e-6)
    assert np.isclose(ours.sum(), 1.0) and np.allclose(ours, ours.T)


def test_q_matrix_normalized():
    Y = np.random.default_rng(3).normal(size=(10, 2))
    Q, W = q_matrix(Y)
    assert np.isclose(Q.sum(), 1.0, atol=1e-9) and np.all(np.diag(W) == 0)


def test_kl_gradient_matches_finite_differences():
    rng = np.random.default_rng(4)
    P = joint_probabilities(rng.normal(size=(15, 4)), 4.0)
    Y = rng.normal(size=(15, 2))
    g = kl_gradient(P, Y)
    num = np.zeros_like(Y)
    for i in range(15):
        for d in range(2):
            Yp, Ym = Y.copy(), Y.copy()
            Yp[i, d] += 1e-6
            Ym[i, d] -= 1e-6
            num[i, d] = (kl_divergence(P, Yp) - kl_divergence(P, Ym)) / 2e-6
    assert np.abs(g - num).max() < 1e-6


def test_tsne_lowers_kl_and_preserves_neighbours():
    X, _ = load_digits(return_X_y=True)
    X = X[np.random.default_rng(0).choice(len(X), 150, replace=False)]
    Y_short, kl_short = tsne(X, perplexity=20, n_iter=10, seed=0)
    Y, kl = tsne(X, perplexity=20, n_iter=1000, seed=0)   # converged: 400 left it on the 0.9 edge
    assert kl < kl_short
    assert knn_preservation(X, Y, 10) > knn_preservation(X, pca_2d(X), 10)
    assert trustworthiness(X, Y, n_neighbors=10) > 0.9


def test_tsne_is_deterministic_given_seed():
    X = np.random.default_rng(5).normal(size=(40, 5))
    a, _ = tsne(X, perplexity=8, n_iter=30, seed=3)
    b, _ = tsne(X, perplexity=8, n_iter=30, seed=3)
    assert np.array_equal(a, b)


def test_knn_preservation_identity_and_range():
    X = np.random.default_rng(6).normal(size=(30, 3))
    assert knn_preservation(X, X, 5) == 1.0
    assert 0.0 <= knn_preservation(X, X[:, :1], 5) <= 1.0


def test_pca_2d_matches_sklearn_distances():
    X, _ = load_digits(return_X_y=True)
    assert np.allclose(sq_dists(pca_2d(X)), sq_dists(PCA(2).fit_transform(X)), atol=1e-6)


def test_classical_mds_on_euclidean_distances_is_pca(roll):
    X, _ = roll
    Y, eig = classical_mds(sq_dists(X), 2)
    assert np.allclose(sq_dists(Y), sq_dists(PCA(2).fit_transform(X)), atol=1e-6)
    assert np.all(eig[:3] > 0) and abs(eig[3]) < 1e-6 * eig[0]


def test_classical_mds_recovers_exact_distances_when_dimension_suffices():
    X = np.random.default_rng(7).normal(size=(12, 3))
    Y, _ = classical_mds(sq_dists(X), 3)
    assert np.allclose(sq_dists(Y), sq_dists(X), atol=1e-8)


def test_floyd_warshall_matches_scipy(roll):
    X, _ = roll
    W = knn_graph(X, 6)
    ref = shortest_path(np.where(np.isinf(W), 0, W), directed=False)
    assert np.allclose(floyd_warshall(W), ref)


def test_knn_graph_matches_sklearn_and_is_symmetric(roll):
    X, _ = roll
    W = knn_graph(X, 5)
    assert np.array_equal(W, W.T)
    A = kneighbors_graph(X, 5, mode="distance").toarray()
    A = np.where((A > 0) | (A.T > 0), np.maximum(A, A.T), 0)
    assert np.array_equal(np.isfinite(W) & (W > 0), A > 0)
    assert np.allclose(W[A > 0], A[A > 0])


def test_isomap_matches_sklearn_up_to_isometry(roll):
    X, _ = roll
    ours = isomap(X, 8, 2)
    sk = Isomap(n_neighbors=8, n_components=2).fit_transform(X)
    assert np.allclose(sq_dists(ours), sq_dists(sk), atol=1e-6)


def test_isomap_unrolls_and_rejects_disconnected_graph(roll):
    X, t = make_swiss_roll(600, random_state=0)
    Y = isomap(X, 5, 2)
    assert max(abs(spearman(Y[:, 0], t)), abs(spearman(Y[:, 1], t))) > 0.95
    with pytest.raises(ValueError):
        isomap(X, 1, 2)
    assert not np.isfinite(floyd_warshall(knn_graph(X, 3))).all()


def test_spearman_known_values():
    a = np.arange(10.0)
    assert np.isclose(spearman(a, a ** 3), 1.0)
    assert np.isclose(spearman(a, -a), -1.0)


# ----------------------------------------------------------------- exercises

def test_exercise1_triangle_mds():
    Y, err = triangle_mds()
    assert Y.shape == (3, 2) and err < 1e-10


def test_exercise2_perplexity_values():
    assert np.isclose(perplexity(np.full(7, 1 / 7)), 7.0)
    assert np.isclose(perplexity([0.5, 0.25, 0.25]), 2 ** 1.5)
    assert np.isclose(perplexity([1.0, 0.0]), 1.0)


def test_exercise3_outlier_keeps_weight(roll):
    X, _ = roll
    Xo = np.vstack([X[:100], [[100.0, 100.0, 100.0]]])
    assert min_row_sum_ratio(Xo) >= 1.0 - 1e-9
    assert min_row_sum_ratio(Xo) < 1.5          # the outlier is picked by nobody, so it sits near the bound


def test_exercise4_smallest_connected_k(roll):
    X, _ = roll
    k = smallest_connected_k(X)
    assert 1 <= k <= 10
    assert np.isfinite(floyd_warshall(knn_graph(X, k))).all()
    if k > 1:
        assert not np.isfinite(floyd_warshall(knn_graph(X, k - 1))).all()


def test_exercise5_umap_fuzzy_graph(roll):
    X, _ = roll
    k = 10
    W = umap_fuzzy_graph(X[:120], n_neighbors=k)
    assert np.allclose(W, W.T) and W.min() >= 0 and W.max() <= 1 + 1e-12
    assert np.all(np.diag(W) == 0)
    # every point is fully connected to its nearest neighbour
    D = sq_dists(X[:120])
    np.fill_diagonal(D, np.inf)
    nn = D.argmin(axis=1)
    assert np.allclose(W[np.arange(120), nn], 1.0)


# ---------- locally linear embedding ----------

def test_lle_weights_sum_to_one_and_reconstruct_a_plane_exactly():
    from lle_scratch import reconstruction_weights
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.normal(size=(80, 2)), np.zeros(80)])           # a flat sheet inside 3-D
    W = reconstruction_weights(X, 6, reg=1e-9)
    assert np.allclose(W.sum(axis=1), 1.0)
    assert (np.count_nonzero(W, axis=1) <= 6).all()
    assert np.allclose(W @ X, X, atol=1e-4)                                  # affine hull of neighbours contains x


def test_lle_matches_sklearn_standard_lle():
    from sklearn.datasets import make_swiss_roll
    from sklearn.manifold import LocallyLinearEmbedding
    from lle_scratch import lle
    X, _ = make_swiss_roll(300, random_state=0)
    ours = lle(X, 12, 2)
    ref = LocallyLinearEmbedding(n_neighbors=12, n_components=2, method="standard", eigen_solver="dense").fit_transform(X)
    for j in range(2):
        assert abs(np.corrcoef(ours[:, j], ref[:, j])[0, 1]) > 0.99


def test_lle_embedding_is_centered_orthonormal_and_unrolls_the_roll_at_small_k():
    from sklearn.datasets import make_swiss_roll
    from isomap_scratch import spearman
    from lle_scratch import lle
    X, t = make_swiss_roll(600, random_state=0)
    Y = lle(X, 8, 2)
    assert np.allclose(Y.mean(axis=0), 0.0, atol=1e-8)                       # orthogonal to the skipped constant vector
    assert np.allclose(Y.T @ Y, np.eye(2), atol=1e-8)
    assert max(abs(spearman(Y[:, 0], t)), abs(spearman(Y[:, 1], t))) > 0.95
