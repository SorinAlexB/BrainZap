import math

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from serving_guard import (ConformalClassifier, ConformalRegressor, FeatureRanges, GuardedModel, JointGuard,
                           conformal_quantile)


def cars(rng, n):
    age = rng.uniform(0, 10, n)
    miles = np.clip(15000 * age + rng.normal(0, 8000, n), 0, None)
    return np.c_[age, miles], 30000 - 1800 * age - 0.12 * miles + rng.normal(0, 1500, n)


def test_ranges_flag_only_the_outside_feature():
    X = np.array([[0.0, 0.0], [10.0, 100.0]])
    g = FeatureRanges(margin=0.1).fit(X)
    assert g.outside(np.array([5.0, 50.0])) == []
    assert g.outside(np.array([10.9, 50.0])) == []          # inside the 10% margin
    assert g.outside(np.array([11.1, -20.0])) == [0, 1]


def test_joint_guard_catches_what_ranges_miss():
    X, _ = cars(np.random.default_rng(0), 2000)
    ranges, joint = FeatureRanges().fit(X), JointGuard(0.995).fit(X)
    new_but_far = np.array([0.5, 150000.0])
    assert ranges.outside(new_but_far) == []
    assert joint.is_novel(new_but_far)
    assert not joint.is_novel(np.array([5.0, 75000.0]))
    assert abs(float(np.mean(joint.distance(X) > joint.threshold)) - 0.005) < 0.002


def test_mahalanobis_matches_the_formula_and_whitens():
    rng = np.random.default_rng(1)
    X = rng.multivariate_normal([1, 2], [[4, 1.5], [1.5, 1]], size=500)
    g = JointGuard().fit(X)
    x = np.array([3.0, 1.0])
    d = x - X.mean(axis=0)
    assert g.distance(x)[0] == pytest.approx(math.sqrt(d @ np.linalg.inv(np.cov(X, rowvar=False)) @ d))


def test_conformal_quantile_rank_and_small_n():
    s = np.arange(1, 10.0)                                   # 1..9
    assert conformal_quantile(s, 0.2) == 8.0                 # ceil(10 * 0.8) = 8th smallest
    assert conformal_quantile(s, 0.05) == float("inf")       # ceil(10 * 0.95) = 10 > 9
    assert conformal_quantile(s[::-1], 0.2) == 8.0           # order does not matter


def test_regression_coverage_is_one_minus_alpha_and_width_grows():
    out = {}
    for alpha in (0.2, 0.05):
        cover, q = [], []
        for seed in range(60):
            r = np.random.default_rng(seed)
            (Xa, ya), (Xc, yc), (Xt, yt) = cars(r, 300), cars(r, 200), cars(r, 500)
            cr = ConformalRegressor(LinearRegression().fit(Xa, ya).predict).calibrate(Xc, yc, alpha)
            lo, hi = cr.interval(Xt)
            cover.append(np.mean((yt >= lo) & (yt <= hi)))
            q.append(cr.q)
        out[alpha] = (np.mean(cover), np.mean(q))
    assert abs(out[0.2][0] - 0.8) < 0.02 and abs(out[0.05][0] - 0.95) < 0.015
    assert out[0.05][1] > out[0.2][1]


def test_classification_sets_cover_and_grow_as_alpha_shrinks():
    from sklearn.datasets import load_digits
    from sklearn.linear_model import LogisticRegression
    d = load_digits()
    idx = np.random.default_rng(0).permutation(len(d.target))
    tr, ca, te = idx[:600], idx[600:1100], idx[1100:]
    clf = LogisticRegression(max_iter=300).fit(d.data[tr], d.target[tr])
    pc, pt = clf.predict_proba(d.data[ca]), clf.predict_proba(d.data[te])
    sizes = []
    for alpha in (0.2, 0.05, 0.01):
        sets = ConformalClassifier().calibrate(pc, d.target[ca], alpha).sets(pt)
        cover = np.mean([y in s for y, s in zip(d.target[te], sets)])
        assert cover >= 1 - alpha - 0.04
        sizes.append(np.mean([len(s) for s in sets]))
    assert sizes == sorted(sizes)


def make_guarded(**kw):
    return GuardedModel(model=lambda x: 1.0, in_domain=lambda x: x[0] < 10, fallback=lambda x: -1.0,
                        window=10, degrade_at=0.2, off_at=0.6, recover_at=0.1, **kw)


def test_guarded_model_states():
    g = make_guarded()
    good, bad = np.array([1.0]), np.array([99.0])
    assert g.predict(good) == {"state": "normal", "ood_share": 0.0, "value": 1.0}
    assert g.state == "normal"
    for _ in range(2):
        out = g.predict(bad)                                  # share 2/3 at the first bad request -> off
    assert out["state"] == "off" and out["value"] is None and "error" in out
    for _ in range(10):
        out = g.predict(good)
    assert out["state"] == "normal" and out["value"] == 1.0


def test_guarded_model_degraded_in_the_middle():
    g = make_guarded()
    for _ in range(8):
        g.predict(np.array([1.0]))
    out = g.predict(np.array([99.0]))                         # share 1/9: still normal
    assert out["state"] == "normal"
    out = g.predict(np.array([99.0]))                         # share 2/10 = 0.2 -> degraded
    assert out["state"] == "degraded" and out["value"] == -1.0 and out["warning"]
    assert g.state == "degraded"


def test_guarded_model_rejects_bad_thresholds():
    with pytest.raises(ValueError):
        GuardedModel(lambda x: 0, lambda x: True, lambda x: 0, degrade_at=0.5, off_at=0.4)


def test_coverage_under_shift_solution():
    from serving_solutions import coverage_under_shift
    c1, c25 = coverage_under_shift(1.0, repetitions=20), coverage_under_shift(2.5, repetitions=20)
    assert abs(c1 - 0.9) < 0.03
    assert c25 < 0.75
