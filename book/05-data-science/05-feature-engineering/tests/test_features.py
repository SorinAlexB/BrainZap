import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction import FeatureHasher
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler, TargetEncoder

from features_scratch import (OneHotScratch, StandardScalerScratch, TargetEncoderScratch, cyclical,
                              hash_features, make_rentals)
from feature_engineering_solutions import (MinMaxScalerScratch, expanding_target_encoding, feature_cross,
                                           xor_accuracies)

rng = np.random.default_rng(0)


def test_make_rentals_shape_and_determinism():
    a, b = make_rentals(300, seed=3), make_rentals(300, seed=3)
    pd.testing.assert_frame_equal(a, b)
    assert list(a.columns) == ["area", "rooms", "neighborhood", "month", "balcony", "agent_id", "rent"]
    assert (a["rent"] > 0).all() and a["month"].between(1, 12).all()


def test_standard_scaler_matches_sklearn():
    X = rng.normal(5, 3, size=(100, 3))
    X[:, 2] = 7.0                                              # constant column
    mine = StandardScalerScratch().fit(X[:60])
    ref = StandardScaler().fit(X[:60])
    assert np.allclose(mine.transform(X), ref.transform(X))


def test_one_hot_matches_sklearn_with_unknowns():
    train = np.array(["b", "a", "c", "a"])
    test = np.array(["a", "z", "c"])
    mine = OneHotScratch().fit(train).transform(test)
    ref = OneHotEncoder(handle_unknown="ignore").fit(train.reshape(-1, 1)).transform(test.reshape(-1, 1)).toarray()
    assert np.array_equal(mine, ref)
    assert mine[1].sum() == 0


def test_target_encoder_matches_sklearn_formula():
    df = make_rentals(800)
    y = np.log(df["rent"].to_numpy())
    cats = df["neighborhood"].to_numpy()
    for m in [0.5, 10.0]:
        mine = TargetEncoderScratch(m=m).fit(cats, y).transform(np.append(cats, "unseen"))
        ref = TargetEncoder(smooth=m, target_type="continuous").fit(cats.reshape(-1, 1), y)
        assert np.allclose(mine[:-1], ref.transform(cats.reshape(-1, 1))[:, 0])
        assert mine[-1] == pytest.approx(y.mean())


def test_target_encoder_cross_fitting_never_uses_own_row():
    cats = np.array(["a", "b", "c", "d", "e", "f"])           # every level appears once
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    enc = TargetEncoderScratch(m=0.0, n_splits=3).fit_transform(cats, y)
    # Each level is unseen in the other folds, so each row gets the other folds' mean, never its own y.
    assert not np.any(np.isclose(enc, y))


def test_cross_fitting_removes_fake_signal():
    df = make_rentals()
    y = np.log(df["rent"].to_numpy())
    a = df["agent_id"].to_numpy()
    naive = TargetEncoderScratch(m=1.0).fit(a, y).transform(a)
    crossed = TargetEncoderScratch(m=1.0).fit_transform(a, y)
    assert np.corrcoef(naive, y)[0, 1] > 0.4
    assert abs(np.corrcoef(crossed, y)[0, 1]) < 0.1


def test_hash_features_match_feature_hasher():
    vals = [f"user{i}" for i in range(200)]
    for alt in (True, False):
        ref = FeatureHasher(n_features=32, input_type="string", alternate_sign=alt).transform([[v] for v in vals])
        assert np.array_equal(hash_features(vals, 32, alternate_sign=alt), ref.toarray())


def test_cyclical_properties():
    C = cyclical(np.arange(1, 13), 12)
    assert np.allclose((C ** 2).sum(axis=1), 1.0)
    d = np.linalg.norm(np.diff(np.vstack([C, C[:1]]), axis=0), axis=1)
    assert np.allclose(d, d[0])                                # all consecutive months equally far apart


def test_min_max_scaler():
    X = rng.normal(size=(50, 2))
    test = np.vstack([X, [[10.0, -10.0]]])
    for clip in (False, True):
        mine = MinMaxScalerScratch(clip=clip).fit(X).transform(test)
        ref = MinMaxScaler(clip=clip).fit(X).transform(test)
        assert np.allclose(mine, ref)


def test_feature_cross_and_xor():
    assert feature_cross(["a", "b"], [1, 2]).tolist() == ["a|1", "b|2"]
    sep, crossed = xor_accuracies()
    assert sep < 0.6 and crossed == 1.0


def test_expanding_target_encoding_matches_brute_force():
    n = 120
    df = pd.DataFrame({"k": rng.choice(list("abcd"), n), "t": rng.integers(0, 30, n), "y": rng.normal(size=n)})
    enc = expanding_target_encoding(df, "k", "y", "t", m=2.0)
    for i, r in df.iterrows():
        earlier = df[df["t"] < r["t"]]
        prior = earlier["y"].mean() if len(earlier) else 0.0
        same = earlier[earlier["k"] == r["k"]]
        expected = (same["y"].sum() + 2.0 * prior) / (len(same) + 2.0)
        assert enc[i] == pytest.approx(expected)


# ---------- more numeric transforms and the custom transformer ----------

def test_rbf_similarity_matches_sklearn():
    from sklearn.metrics.pairwise import rbf_kernel
    from features_scratch import rbf_similarity
    rng = np.random.default_rng(0)
    x, m = rng.normal(size=(40, 2)), rng.normal(size=(3, 2))
    assert np.allclose(rbf_similarity(x, m, 0.7), rbf_kernel(x, m, gamma=0.7), atol=1e-12)
    assert np.allclose(rbf_similarity(x[:, 0], [0.5], 2.0)[:, 0], np.exp(-2.0 * (x[:, 0] - 0.5) ** 2))


def test_target_transformer_equals_manual_log_exp():
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.linear_model import Ridge
    rng = np.random.default_rng(1)
    X = rng.normal(size=(100, 3))
    y = np.exp(X @ [0.3, -0.2, 0.1] + rng.normal(0, 0.1, 100))
    ttr = TransformedTargetRegressor(Ridge(1.0), func=np.log, inverse_func=np.exp).fit(X, y)
    manual = np.exp(Ridge(1.0).fit(X, np.log(y)).predict(X))
    assert np.allclose(ttr.predict(X), manual, atol=1e-12)
    # exp(mean log y) is the geometric mean: below the mean for positive, non-constant y
    assert np.exp(np.log(y).mean()) < y.mean()


def test_ratio_feature_carries_the_signal():
    from features_scratch import make_blocks
    b = make_blocks()
    r = b["total_rooms"] / b["households"]
    assert abs(np.corrcoef(r, b["price"])[0, 1]) > 0.8 > abs(np.corrcoef(b["households"], b["price"])[0, 1])


def test_custom_transformers_pass_check_estimator_and_clone():
    import warnings
    from sklearn.base import clone
    from sklearn.utils.estimator_checks import check_estimator
    from cluster_similarity import CenterShift, ClusterSimilarity
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        check_estimator(CenterShift())
        check_estimator(ClusterSimilarity(n_clusters=3, random_state=0))
    cs = ClusterSimilarity(n_clusters=5, gamma=0.3, random_state=2)
    assert clone(cs).get_params() == {"n_clusters": 5, "gamma": 0.3, "random_state": 2}


def test_cluster_similarity_output_names_and_range():
    from cluster_similarity import ClusterSimilarity
    X = np.random.default_rng(0).uniform(0, 10, (60, 2))
    cs = ClusterSimilarity(n_clusters=4, random_state=0).fit(X)
    out = cs.transform(X)
    assert out.shape == (60, 4) and out.min() > 0 and out.max() <= 1
    assert list(cs.get_feature_names_out()) == [f"cluster_{i}_similarity" for i in range(4)]
    assert cs.kmeans_.cluster_centers_.shape == (4, 2)
