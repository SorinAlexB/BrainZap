import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.metrics import ndcg_score
from sklearn.metrics.pairwise import cosine_similarity

from recsys_scratch import (
    ALS, BiasBaseline, FunkSVD, GlobalMean, ItemKNN, Popularity, Ratings, als_objective,
    als_solve_side, dcg_at_k, evaluate_ranking, make_synthetic_ratings, ndcg_at_k,
    precision_at_k, recall_at_k, recommend_top_k, rmse, split_ratings, to_dense,
)
from recsys_solutions import (
    ImplicitALS, catalog_coverage, fold_in_user, hand_metrics,
)


@pytest.fixture(scope="module")
def small():
    d = make_synthetic_ratings(n_users=120, n_items=80, ratings_per_user=(8, 30), seed=3)
    return d, *split_ratings(d, seed=3)


def test_synthetic_data_is_valid_and_deterministic():
    d1 = make_synthetic_ratings(n_users=50, n_items=40, seed=1)
    d2 = make_synthetic_ratings(n_users=50, n_items=40, seed=1)
    assert np.array_equal(d1.ratings, d2.ratings) and np.array_equal(d1.items, d2.items)
    assert set(np.unique(d1.ratings)) <= {1.0, 2.0, 3.0, 4.0, 5.0}
    # No user rates the same item twice.
    pairs = d1.users * d1.n_items + d1.items
    assert len(np.unique(pairs)) == len(pairs)


def test_split_is_disjoint_and_keeps_every_user(small):
    d, train, test = small
    assert len(train) + len(test) == len(d)
    assert set(np.unique(train.users)) == set(np.unique(d.users))
    tr = set(zip(train.users.tolist(), train.items.tolist()))
    te = set(zip(test.users.tolist(), test.items.tolist()))
    assert not tr & te


def test_bias_baseline_matches_ridge_on_one_hot_design(small):
    _, train, _ = small
    reg = 5.0
    model = BiasBaseline(reg=reg, n_iters=500).fit(train)
    X = np.zeros((len(train), train.n_users + train.n_items))
    X[np.arange(len(train)), train.users] = 1
    X[np.arange(len(train)), train.n_users + train.items] = 1
    ridge = Ridge(alpha=reg, fit_intercept=False, solver="cholesky").fit(X, train.ratings - model.mu_)
    assert np.allclose(model.bu_, ridge.coef_[: train.n_users], atol=1e-6)
    assert np.allclose(model.bi_, ridge.coef_[train.n_users:], atol=1e-6)


def test_global_mean_and_baseline_order(small):
    _, train, test = small
    gm = rmse(test.ratings, GlobalMean().fit(train).predict(test.users, test.items))
    bb = rmse(test.ratings, BiasBaseline().fit(train).predict(test.users, test.items))
    assert bb < gm


def test_item_knn_similarity_matches_sklearn_cosine(small):
    _, train, _ = small
    knn = ItemKNN().fit(train)
    expected = cosine_similarity(knn.Z_.T)
    np.fill_diagonal(expected, 0.0)
    assert np.allclose(knn.sim_, expected, atol=1e-12)
    assert np.allclose(knn.sim_, knn.sim_.T)


def test_funk_svd_single_step_is_half_lr_times_gradient():
    # One rating, one epoch: the update must equal -lr/2 * gradient of
    # (r - r_hat)^2 + reg (b_u^2 + b_i^2 + |p|^2 + |q|^2), checked by finite differences.
    data = Ratings(np.array([0]), np.array([0]), np.array([4.0]), 1, 1)
    lr, reg, k, seed = 0.05, 0.1, 3, 7
    model = FunkSVD(n_factors=k, lr=lr, reg=reg, n_epochs=1, init_std=0.5, seed=seed).fit(data)
    rng = np.random.default_rng(seed)
    p0, q0 = rng.normal(0, 0.5, (1, k))[0], rng.normal(0, 0.5, (1, k))[0]
    mu = 4.0
    theta0 = np.concatenate([[0.0, 0.0], p0, q0])

    def loss(th):
        bu, bi, p, q = th[0], th[1], th[2:2 + k], th[2 + k:]
        e = 4.0 - (mu + bu + bi + p @ q)
        return e ** 2 + reg * (bu ** 2 + bi ** 2 + p @ p + q @ q)

    eps = 1e-6
    grad = np.array([(loss(theta0 + eps * np.eye(len(theta0))[j]) - loss(theta0 - eps * np.eye(len(theta0))[j])) / (2 * eps)
                     for j in range(len(theta0))])
    expected = theta0 - lr / 2 * grad
    got = np.concatenate([[model.bu_[0], model.bi_[0]], model.P_[0], model.Q_[0]])
    assert np.allclose(got, expected, atol=1e-8)


def test_funk_svd_learns_and_regularization_raises_train_error(small):
    _, train, test = small
    m0 = FunkSVD(reg=0.0, n_epochs=15).fit(train)
    m1 = FunkSVD(reg=0.3, n_epochs=15).fit(train)
    assert m0.train_rmse_[-1] < m0.train_rmse_[0]
    assert m0.train_rmse_[-1] < m1.train_rmse_[-1]


def test_als_objective_never_increases(small):
    _, train, _ = small
    model = ALS(n_factors=5, reg=2.0, n_iters=8).fit(train)
    obj = np.array(model.objective_)
    assert np.all(np.diff(obj) <= 1e-8 * obj[0])
    assert obj[-1] < obj[0]
    assert np.isclose(obj[-1], als_objective(train, model.mu_, model.P_, model.Q_, 2.0))


def test_als_half_step_equals_ridge_per_user(small):
    _, train, _ = small
    rng = np.random.default_rng(0)
    Q = rng.normal(size=(train.n_items, 4))
    t = train.ratings - train.ratings.mean()
    P = als_solve_side(train.users, train.items, Q, t, train.n_users, reg=3.0)
    for u in [0, 5, 17, 60]:
        sel = train.users == u
        ridge = Ridge(alpha=3.0, fit_intercept=False).fit(Q[train.items[sel]], t[sel])
        assert np.allclose(P[u], ridge.coef_, atol=1e-10)


def test_als_solve_side_user_without_data_gets_zero():
    P = als_solve_side(np.array([0, 0, 2]), np.array([0, 1, 1]), np.eye(2), np.array([1.0, 2.0, 3.0]), 3, reg=1.0)
    assert np.allclose(P[1], 0.0)
    assert np.allclose(P[0], [0.5, 1.0])   # (I + I)^-1 [1, 2]


def test_precision_recall_basic():
    rec = np.array([3, 7, 1, 9, 4])
    rel = {7, 9, 2}
    assert precision_at_k(rec, rel, 3) == pytest.approx(1 / 3)
    assert recall_at_k(rec, rel, 5) == pytest.approx(2 / 3)
    assert recall_at_k(rec, set(), 5) == 0.0


@pytest.mark.parametrize("seed", range(5))
def test_ndcg_matches_sklearn(seed):
    rng = np.random.default_rng(seed)
    n, k = 30, 10
    gains = rng.integers(0, 4, n).astype(float)
    scores = rng.permutation(n).astype(float)   # distinct scores: no ties
    order = np.argsort(-scores)
    ours = ndcg_at_k(gains[order], gains, k)
    assert ours == pytest.approx(ndcg_score(gains[None, :], scores[None, :], k=k), abs=1e-12)


def test_dcg_perfect_ranking_and_hand_values():
    assert ndcg_at_k(np.array([3.0, 2.0, 1.0, 0.0]), np.array([0.0, 1.0, 2.0, 3.0]), 4) == pytest.approx(1.0)
    assert dcg_at_k(np.array([1.0, 1.0]), 2) == pytest.approx(1 + 1 / np.log2(3))
    h = hand_metrics()
    assert h["ndcg@3"] == pytest.approx(0.3107, abs=1e-4)
    assert h["ndcg@5"] == pytest.approx(0.4803, abs=1e-4)
    rec = np.array([3, 7, 1, 9, 4])
    gains = np.zeros(10)
    gains[[7, 9, 2]] = [5, 4, 5]
    assert ndcg_at_k(gains[rec], gains, 3) == pytest.approx(h["ndcg@3"])
    assert ndcg_at_k(gains[rec], gains, 5) == pytest.approx(h["ndcg@5"])


def test_recommend_top_k_excludes_seen(small):
    _, train, _ = small
    pop = Popularity().fit(train)
    seen = train.items[train.users == 0]
    top = recommend_top_k(pop, 0, train.n_items, seen, k=10)
    assert len(top) == 10 and not set(top.tolist()) & set(seen.tolist())


def test_fold_in_matches_als_half_step(small):
    _, train, _ = small
    model = ALS(n_factors=4, reg=2.0, n_iters=3).fit(train)
    t = train.ratings - model.mu_
    P = als_solve_side(train.users, train.items, model.Q_, t, train.n_users, 2.0)
    sel = train.users == 9
    p = fold_in_user(model.Q_, model.mu_, train.items[sel], train.ratings[sel], 2.0)
    assert np.allclose(p, P[9])


def test_catalog_coverage():
    assert catalog_coverage([np.array([0, 1]), np.array([1, 0])], 10) == pytest.approx(0.2)
    assert catalog_coverage([np.array([0, 1]), np.array([2, 3])], 4) == pytest.approx(1.0)
    assert catalog_coverage([], 4) == 0.0


def test_implicit_als_decreases_objective_and_beats_popularity():
    d = make_synthetic_ratings(n_users=200, n_items=120, seed=5)
    train, test = split_ratings(d, seed=5)
    model = ImplicitALS().fit(train)
    assert np.all(np.diff(model.objective_) <= 1e-8 * model.objective_[0])
    ours = evaluate_ranking(model, train, test)["precision"]
    pop = evaluate_ranking(Popularity().fit(train), train, test)["precision"]
    assert ours > pop


def test_to_dense_roundtrip(small):
    _, train, _ = small
    R = to_dense(train)
    assert np.count_nonzero(~np.isnan(R)) == len(train)
    assert np.allclose(R[train.users, train.items], train.ratings)


def test_recommend_for_new_user(small):
    from recsys_solutions import recommend_for_new_user
    _, train, _ = small
    model = ALS(n_factors=4, reg=2.0, n_iters=5).fit(train)
    top = recommend_for_new_user(model, [0, 1, 2], [5.0, 5.0, 1.0], k=10)
    assert len(top) == 10 and not {0, 1, 2} & set(top.tolist())
    # The top item has the highest folded-in score among unrated items.
    p = fold_in_user(model.Q_, model.mu_, [0, 1, 2], [5.0, 5.0, 1.0], model.reg)
    scores = model.Q_ @ p
    scores[[0, 1, 2]] = -np.inf
    assert top[0] == int(np.argmax(scores))


def test_popularity_covers_less_of_the_catalogue_than_puresvd():
    from sklearn.decomposition import TruncatedSVD
    d = make_synthetic_ratings(n_users=200, n_items=120, seed=2)
    train, _ = split_ratings(d, seed=2)
    seen = [train.items[train.users == u] for u in range(train.n_users)]
    pop = Popularity().fit(train)
    R = np.nan_to_num(to_dense(train))
    svd = TruncatedSVD(5, random_state=0)
    S = svd.fit_transform(R) @ svd.components_

    class Pure:
        def predict(self, users, items):
            return S[users, items]

    cov = {name: catalog_coverage([recommend_top_k(m, u, train.n_items, seen[u]) for u in range(train.n_users)],
                                  train.n_items)
           for name, m in [("pop", pop), ("svd", Pure())]}
    assert cov["pop"] < cov["svd"]
