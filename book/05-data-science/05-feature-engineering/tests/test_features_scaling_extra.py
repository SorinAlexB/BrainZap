import numpy as np
import pytest
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_score
from sklearn.preprocessing import PowerTransformer

from features_hashing_extra import (any_collision_prob, fit_cross_embedding, find_colliding_salt, hash_bits,
                                    int64_abs_demo, make_rank2_demand, one_hot_cross_estimate, salted_bucket,
                                    simulate_any_collision, stable_hash, zipf_categories)
from sklearn.preprocessing import MultiLabelBinarizer, QuantileTransformer, StandardScaler
from scipy import stats

from features_scaling_extra import (Winsorizer, boxcox_lambda, boxcox_transform, bulk_stats, clip_scale, condition_number,
                                    count_encode, ecdf_transform, gd_iterations, ks_to_uniform, last_n, list_length,
                                    make_rating_task, make_skewed_column, make_skewed_task, make_tag_task, make_two_scale,
                                    minmax_scale, multi_hot, percentile_features, relative_frequency, ridge_shrinkage)
from feature_engineering_solutions import robust_scale


def test_winsorizer_learns_on_train_and_clips_test():
    tr = np.arange(101, dtype=float).reshape(-1, 1)
    w = Winsorizer(0.1, 0.9).fit(tr)
    out = w.transform(np.array([[-50.0], [50.0], [500.0]]))
    assert out[:, 0].tolist() == [10.0, 50.0, 90.0]
    assert clone(w).get_params() == {"lower": 0.1, "upper": 0.9}


def test_power_transform_reduces_skew():
    x = make_skewed_task(2000, glitch_rate=0.0)[["income"]].to_numpy()
    z = PowerTransformer("box-cox").fit_transform(x)
    skew = lambda a: float(((a - a.mean()) ** 3).mean() / a.std() ** 3)
    assert abs(skew(z)) < 0.2 < skew(x)


def test_clip_then_log_beats_plain_log_with_glitches():
    d = make_skewed_task()
    X, y = d[["income"]].to_numpy(), d["y"].to_numpy()
    cv = KFold(5, shuffle=True, random_state=0)
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer, StandardScaler
    plain = make_pipeline(FunctionTransformer(np.log), StandardScaler(), Ridge(1.0))
    clipped = make_pipeline(Winsorizer(0.01, 0.99), FunctionTransformer(np.log), StandardScaler(), Ridge(1.0))
    assert cross_val_score(clipped, X, y, cv=cv).mean() > cross_val_score(plain, X, y, cv=cv).mean() + 0.1


def test_multi_hot_shape_unseen_and_length():
    m = multi_hot([["a", "c"], [], ["zzz"]], ["a", "b", "c"])
    assert m.tolist() == [[1, 0, 1], [0, 0, 0], [0, 0, 0]]
    assert list_length([["a", "c"], []]).ravel().tolist() == [2.0, 0.0]


def test_multi_hot_beats_length_on_tag_task():
    lists, y, vocab = make_tag_task(1500)
    cv = KFold(5, shuffle=True, random_state=0)
    assert cross_val_score(Ridge(1.0), multi_hot(lists, vocab), y, cv=cv).mean() > 0.8
    assert cross_val_score(Ridge(1.0), list_length(lists), y, cv=cv).mean() < 0.1


def test_standardizing_cuts_condition_number_and_iterations():
    X, y = make_two_scale()
    Xs = StandardScaler().fit_transform(X)
    assert condition_number(Xs) < 1.1 and condition_number(X) > 1e5
    assert gd_iterations(Xs, y) * 10 <= gd_iterations(X, y, max_iter=20_000)


def test_ridge_shrinks_the_small_scale_feature_more_unless_scaled():
    X, y = make_two_scale()
    raw = ridge_shrinkage(X, y, 500.0)
    assert raw[0] < 0.6 and raw[1] > 0.99
    std = ridge_shrinkage(StandardScaler().fit_transform(X), y, 500.0)
    assert abs(std[0] - std[1]) < 0.01


def test_clip_scale_maps_domain_and_clips():
    assert clip_scale([0, 100, 200, 300, -5], 0, 200).tolist() == [-1.0, 0.0, 1.0, 1.0, -1.0]


def test_winsorizer_equals_np_clip_and_ignores_test_rows():
    col = make_skewed_column()
    w = Winsorizer(0.01, 0.99).fit(col[:, None])
    lo, hi = np.quantile(col, [0.01, 0.99])
    assert np.array_equal(w.transform(col[:, None])[:, 0], np.clip(col, lo, hi))
    before = (w.lo_.copy(), w.hi_.copy())
    w.transform(np.array([[1e9], [-1e9]]))
    assert (w.lo_ == before[0]).all() and (w.hi_ == before[1]).all()


def test_minmax_is_crushed_by_extremes_but_winsorizing_is_not():
    col = make_skewed_column()
    spread = lambda z: np.subtract(*np.quantile(z, [0.95, 0.05]))
    w = Winsorizer(0.01, 0.99).fit(col[:, None])
    wz = 2 * (w.transform(col[:, None])[:, 0] - w.lo_[0]) / (w.hi_[0] - w.lo_[0]) - 1
    assert spread(minmax_scale(col, col)) < 0.05 < 0.5 < spread(wz)


def test_boxcox_lambda_agrees_with_scipy_and_transform_by_hand():
    col = make_skewed_column()
    assert abs(boxcox_lambda(col) - stats.boxcox(col)[1]) < 0.05
    assert boxcox_transform([1.0, np.e], 0.0).tolist() == [0.0, 1.0]
    assert boxcox_transform([4.0], 2.0)[0] == pytest.approx(7.5)


def test_ecdf_is_uniform_without_ties_matches_sklearn_and_breaks_with_ties():
    col = make_skewed_column()
    u = ecdf_transform(col, col)
    assert ks_to_uniform(u) < 0.05
    q = QuantileTransformer(n_quantiles=1000).fit_transform(col[:, None])[:, 0]
    assert np.abs(u - q).max() < 0.01
    tied = np.r_[np.zeros(2000), np.arange(1, 3001, dtype=float)]
    assert ks_to_uniform(ecdf_transform(tied, tied)) > 0.3


def test_list_features_by_hand():
    b = bulk_stats([[1.0, 2.0, 6.0], [], [5.0]])
    assert b[0].tolist() == [3, 3, 2, 1, 6] and b[1][0] == 0 and np.isnan(b[1][1:]).all()
    assert percentile_features([[1, 2, 6]], (10, 50, 90))[0].tolist() == pytest.approx([1.2, 2.0, 5.2])
    assert np.isnan(last_n([3, 1, 4], 4)[0]) and last_n([3, 1, 4], 4)[1:].tolist() == [3, 1, 4]
    assert last_n([1, 2, 3, 4, 5, 6], 4).tolist() == [3, 4, 5, 6]
    assert last_n([], 2, pad=0.0).tolist() == [0.0, 0.0]


def test_categorical_list_encodings_and_one_item_is_one_hot():
    vocab = ["a", "b", "c"]
    lists = [["a", "b", "a"], ["c"], [], ["b", "z"]]
    assert count_encode(lists, vocab)[0].tolist() == [2, 1, 0]
    assert relative_frequency(lists, vocab)[0].tolist() == pytest.approx([2 / 3, 1 / 3, 0])
    assert relative_frequency(lists, vocab)[2].tolist() == [0, 0, 0]
    mh = multi_hot(lists, vocab)
    clean = [[t for t in r if t in vocab] for r in lists]
    assert np.array_equal(mh, MultiLabelBinarizer(classes=vocab).fit(lists).transform(clean))
    assert multi_hot([["b"]], vocab).tolist() == [[0, 1, 0]]


def test_both_representations_beat_either_alone():
    from sklearn.linear_model import LinearRegression
    rating, dist, y_r, y_d = make_rating_task()
    cv = KFold(5, shuffle=True, random_state=0)
    r2 = lambda X, y: cross_val_score(LinearRegression(), X, y, cv=cv).mean()
    raw, good = rating[:, None].astype(float), (rating >= 4)[:, None].astype(float)
    assert r2(np.c_[raw, good], y_r) > max(r2(raw, y_r), r2(good, y_r))
    clipped, band = np.minimum(dist, 10.0)[:, None], (dist < 1.0)[:, None].astype(float)
    assert r2(np.c_[clipped, band], y_d) > max(r2(clipped, y_d), r2(band, y_d))


def test_robust_scale():
    z = robust_scale([1, 2, 3, 4, 5], [3, 5])
    assert z[0] == 0 and z[1] == pytest.approx(1.0)


def test_birthday_formula_and_simulation_agree():
    assert any_collision_prob(23, 365) == pytest.approx(0.507, abs=0.001)
    assert simulate_any_collision(23, 365, trials=3000) == pytest.approx(0.507, abs=0.04)
    assert any_collision_prob(1, 100) == 0.0


def test_salt_makes_values_collide_and_hash_is_stable():
    salt = find_colliding_salt("A", "B", "C")
    assert salted_bucket("A", 2, salt) == salted_bucket("B", 2, salt) != salted_bucket("C", 2, salt)
    assert stable_hash("abc", 1000) == stable_hash("abc", 1000)


def test_int64_abs_demo_shows_the_overflow():
    wrapped, safe, python_int = int64_abs_demo()
    assert wrapped < 0 and 0 <= safe < 1000 and python_int == 808


def test_hash_bits_are_deterministic_zero_one():
    b = hash_bits("agent-7", 64)
    assert b.shape == (64,) and set(np.unique(b)) <= {0.0, 1.0}
    assert (b == hash_bits("agent-7", 64)).all()


def test_zipf_categories_are_skewed():
    vals, y = zipf_categories(200, 3000)
    _, counts = np.unique(vals, return_counts=True)
    assert counts.max() > 10 * np.median(counts) and len(y) == 3000


def test_one_hot_cross_leaves_empty_cells_at_zero():
    cell, y, _ = make_rank2_demand(100, 0)
    est = one_hot_cross_estimate(cell, y)
    empty = np.setdiff1d(np.arange(168), cell)
    assert len(empty) > 0 and (est[empty] == 0).all()


def test_cross_embedding_with_shared_readout_beats_one_hot_on_sparse_rows():
    cell, y, table = make_rank2_demand(400, 1)
    net = fit_cross_embedding(cell, y, d=2, epochs=500)
    import torch
    with torch.no_grad():
        emb = net(torch.arange(168)).numpy()
    err_emb = float(((emb - table) ** 2).mean())
    err_one = float(((one_hot_cross_estimate(cell, y) - table) ** 2).mean())
    assert err_emb < err_one
