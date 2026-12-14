import subprocess
import sys

import numpy as np
import pytest
from sklearn.feature_extraction import FeatureHasher
from sklearn.utils.class_weight import compute_class_weight

from mlpat_representation import (bucketize, cooccurrence_embeddings, cosine_matrix,
                                  expected_collision_fraction, feature_cross, hashed_cross,
                                  measured_collision_fraction, one_hot_matmul, stable_hash)
from mlpat_reproducibility import FeatureStore, ModelRegistry, StandardizeTransform, split_of
from mlpat_solutions import (buckets_needed, cross_column_count, point_in_time_join,
                             prior_corrected_probability, split_fractions, stable_across_processes)
from mlpat_training import (TrainState, balanced_class_weights, downsample_majority, init_state,
                            load_checkpoint, make_imbalanced, prior_correct, save_checkpoint,
                            train_steps, upsample_minority)


def test_stable_hash_known_range_and_determinism():
    assert stable_hash("a", 10) == stable_hash("a", 10)
    assert all(0 <= stable_hash(str(i), 7) < 7 for i in range(200))


def test_stable_hash_across_processes():
    assert stable_across_processes()


def test_stable_hash_roughly_uniform():
    counts = np.bincount([stable_hash(f"k{i}", 10) for i in range(20000)], minlength=10)
    assert counts.min() > 1800 and counts.max() < 2200


@pytest.mark.parametrize("n,b", [(1000, 1000), (500, 5000), (2000, 500)])
def test_collision_formula_matches_measurement(n, b):
    vals = [f"user{i}" for i in range(n)]
    assert measured_collision_fraction(vals, b) == pytest.approx(expected_collision_fraction(n, b), abs=0.05)


def test_one_hot_equals_lookup():
    table = np.random.default_rng(0).normal(size=(8, 4))
    ids = np.array([3, 3, 0, 7])
    assert np.allclose(one_hot_matmul(ids, table), table[ids])


def test_embeddings_separate_topics():
    rng = np.random.default_rng(0)
    baskets = []
    for _ in range(400):
        t = int(rng.integers(2))
        baskets.append([int(i) for i in rng.choice(range(5 * t, 5 * t + 5), 3, replace=False)])
    S = cosine_matrix(cooccurrence_embeddings(baskets, 10, 2))
    assert S[:5, :5][~np.eye(5, dtype=bool)].min() > 0.9
    assert S[:5, 5:].max() < 0.3


def test_feature_cross_shape_and_one_hot():
    F = feature_cross(np.array([0, 1, 2]), 3, np.array([1, 0, 1]), 2)
    assert F.shape == (3, 6) and (F.sum(axis=1) == 1).all()
    assert F[2].argmax() == 2 * 2 + 1


def test_hashed_cross_caps_columns():
    F = hashed_cross(np.arange(1000), np.arange(1000)[::-1], 64)
    assert F.shape == (1000, 64)


def test_cross_solves_xor_and_additive_does_not():
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(0)
    xy = rng.uniform(-1, 1, (4000, 2))
    y = ((xy[:, 0] > 0) ^ (xy[:, 1] > 0)).astype(int)
    bx, by = bucketize(xy[:, 0], [0.0]), bucketize(xy[:, 1], [0.0])
    add = np.hstack([np.eye(2)[bx], np.eye(2)[by]])
    cross = feature_cross(bx, 2, by, 2)
    assert LogisticRegression().fit(add, y).score(add, y) < 0.6
    assert LogisticRegression().fit(cross, y).score(cross, y) > 0.99


def test_resampling_balances_classes():
    X, y = make_imbalanced(5000, 0.05, 0)
    for f in (downsample_majority, upsample_minority):
        _, yr = f(X, y)
        assert yr.mean() == pytest.approx(0.5, abs=0.01)


def test_class_weights_match_sklearn():
    _, y = make_imbalanced(5000, 0.05, 0)
    sk = compute_class_weight("balanced", classes=np.array([0, 1]), y=y)
    ours = balanced_class_weights(y)
    assert np.allclose(sk, [ours[0], ours[1]])


def test_prior_correction_recovers_rate():
    from sklearn.linear_model import LogisticRegression
    X, y = make_imbalanced(40000, 0.02, 0)
    Xd, yd = downsample_majority(X, y)
    p = LogisticRegression().fit(Xd, yd).predict_proba(X)[:, 1]
    assert p.mean() > 0.1
    assert prior_correct(p, 0.5, y.mean()).mean() == pytest.approx(y.mean(), abs=0.003)


def test_prior_correct_is_identity_when_rates_equal():
    p = np.array([0.1, 0.5, 0.9])
    assert np.allclose(prior_correct(p, 0.3, 0.3), p)


def test_checkpoint_resume_is_exact(tmp_path):
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 3))
    y = (X @ [1, -1, 2] > 0).astype(int)
    full = train_steps(init_state(3, 5), X, y, 150)
    part = train_steps(init_state(3, 5), X, y, 60)
    save_checkpoint(part, tmp_path / "c.pkl")
    assert not (tmp_path / "c.pkl.tmp").exists()
    resumed = train_steps(load_checkpoint(tmp_path / "c.pkl"), X, y, 90)
    assert np.array_equal(full.w, resumed.w) and resumed.step == 150


def test_weights_only_resume_differs(tmp_path):
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 3))
    y = (X @ [1, -1, 2] > 0).astype(int)
    full = train_steps(init_state(3, 5), X, y, 150)
    part = train_steps(init_state(3, 5), X, y, 60)
    bad = train_steps(TrainState(part.w.copy(), np.zeros(3), 60, init_state(3, 5).rng_state), X, y, 90)
    assert not np.array_equal(full.w, bad.w)


def test_training_reduces_loss():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 3))
    y = (X @ [2, -1, 1] > 0).astype(int)

    def loss(w):
        p = 1 / (1 + np.exp(-X @ w))
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    s = init_state(3, 0)
    before = loss(s.w)
    assert loss(train_steps(s, X, y, 100).w) < before


def test_transform_roundtrip_matches_numpy():
    X = np.random.default_rng(0).normal([5, -2], [2, 0.5], (500, 2))
    t = StandardizeTransform().fit(X)
    Z = StandardizeTransform.from_json(t.to_json()).apply(X)
    assert np.allclose(Z.mean(axis=0), 0, atol=1e-9) and np.allclose(Z.std(axis=0), 1)


def test_split_is_stable_and_proportional():
    keys = [f"k{i}" for i in range(20000)]
    f = split_fractions(keys)
    assert f["train"] == pytest.approx(0.8, abs=0.02) and f["val"] == pytest.approx(0.1, abs=0.02)
    assert split_of("k5") == split_of("k5")


def test_split_independent_of_other_rows():
    keys = [f"k{i}" for i in range(500)]
    before = [split_of(k) for k in keys]
    after = [split_of(k) for k in keys + ["new1", "new2"]][:500]
    assert before == after


def test_feature_store_as_of():
    s = FeatureStore()
    s.write("u", 10, 1.0)
    s.write("u", 20, 5.0)
    assert s.as_of("u", 5) is None
    assert s.as_of("u", 10) == 1.0 and s.as_of("u", 15) == 1.0 and s.as_of("u", 99) == 5.0
    assert s.latest("u") == 5.0 and s.latest("nobody") is None


def test_feature_store_out_of_order_writes():
    s = FeatureStore()
    s.write("u", 20, 5.0)
    s.write("u", 10, 1.0)
    assert s.as_of("u", 12) == 1.0 and s.latest("u") == 5.0


def test_point_in_time_join_differs_from_latest():
    s = FeatureStore()
    s.write("a", 1, 0.0)
    s.write("a", 9, 7.0)
    assert point_in_time_join(s, [("a", 5), ("a", 10), ("b", 5)]) == [0.0, 7.0, None]


def test_registry_split_and_pinning():
    r = ModelRegistry()
    r.register("v1", lambda x: x)
    r.register("v2", lambda x: -x)
    r.set_traffic({"v1": 0.8, "v2": 0.2})
    share = np.mean([r.route(f"id{i}") == "v2" for i in range(10000)])
    assert share == pytest.approx(0.2, abs=0.02)
    assert r.predict(3, "id1", pinned="v2") == ("v2", -3)
    assert r.route("id1") == r.route("id1")
    with pytest.raises(ValueError):
        r.set_traffic({"v1": 0.5, "v3": 0.5})
    with pytest.raises(ValueError):
        r.set_traffic({"v1": 0.5, "v2": 0.4})


def test_feature_hasher_agrees_on_equality():
    H = FeatureHasher(n_features=64, input_type="string").transform([["x"], ["y"], ["x"]])
    assert (H[0] != H[2]).nnz == 0


def test_buckets_needed():
    b = buckets_needed(1000, 0.05)
    assert expected_collision_fraction(1000, b) <= 0.05 < expected_collision_fraction(1000, b - 1)
    assert 19000 < b < 20000


def test_cross_column_count():
    assert cross_column_count([24, 7, 50]) == 8400


def test_prior_corrected_example():
    assert prior_corrected_probability(0.8, 0.5, 0.01) == pytest.approx(0.0388, abs=1e-3)
