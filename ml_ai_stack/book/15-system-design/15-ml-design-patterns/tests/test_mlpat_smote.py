import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.tree import DecisionTreeClassifier

from mlpat_smote import (cv_scores_resample_first, cv_scores_with_resampling, nearest_minority_neighbors,
                         resample_to_ratio, smote_points)
from mlpat_training import make_imbalanced


def test_synthetic_points_lie_in_the_bounding_box_of_their_parents():
    rng = np.random.default_rng(0)
    Xm = rng.normal(size=(40, 4))
    pts, a, b = smote_points(Xm, 500, k=5, per_feature=True, seed=1)
    lo, hi = np.minimum(Xm[a], Xm[b]), np.maximum(Xm[a], Xm[b])
    assert np.all(pts >= lo - 1e-12) and np.all(pts <= hi + 1e-12)
    assert np.all(a != b)


def test_scalar_u_puts_points_on_the_segment_between_parents():
    rng = np.random.default_rng(1)
    Xm = rng.normal(size=(30, 3))
    pts, a, b = smote_points(Xm, 200, k=4, per_feature=False, seed=2)
    u = (pts - Xm[a]) / np.where(Xm[b] - Xm[a] == 0, 1, Xm[b] - Xm[a])
    assert np.allclose(u, u[:, [0]])                       # one u for all features
    assert np.all((u[:, 0] >= 0) & (u[:, 0] <= 1))


def test_parents_are_among_the_k_nearest_minority_neighbors():
    rng = np.random.default_rng(2)
    Xm = rng.normal(size=(50, 3))
    nb = nearest_minority_neighbors(Xm, 5)
    ref = NearestNeighbors(n_neighbors=6).fit(Xm).kneighbors(Xm, return_distance=False)[:, 1:]
    assert all(set(nb[i]) == set(ref[i]) for i in range(50))
    _, a, b = smote_points(Xm, 300, 5, seed=3)
    assert all(b[i] in nb[a[i]] for i in range(300))


def test_class_counts_reach_the_target_ratio():
    X, y = make_imbalanced(5000, 0.03, seed=0)
    for ratio in (0.25, 0.5, 1.0):
        for method in ("smote", "random"):
            Xr, yr, parents = resample_to_ratio(X, y, ratio, method=method)
            assert abs(np.sum(yr == 1) / np.sum(yr == 0) - ratio) < 1e-3
            assert np.sum(yr == 0) == np.sum(y == 0)
            assert len(parents) == len(yr) - len(y)
    Xr, yr, parents = resample_to_ratio(X, y, 0.01)       # already above 1%: unchanged
    assert len(yr) == len(y) and len(parents) == 0


def test_random_oversampling_repeats_existing_rows_while_smote_creates_new_ones():
    X, y = make_imbalanced(3000, 0.05, seed=1)
    old = {tuple(r) for r in X}
    Xr, _, _ = resample_to_ratio(X, y, 1.0, method="random")
    assert all(tuple(r) in old for r in Xr)
    Xs, _, _ = resample_to_ratio(X, y, 1.0, method="smote")
    assert not all(tuple(r) in old for r in Xs[len(y):])


def test_resampling_inside_folds_uses_only_training_rows():
    X, y = make_imbalanced(4000, 0.05, seed=2)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(X, y))
    scores, used = cv_scores_with_resampling(lambda: DecisionTreeClassifier(max_depth=3), X, y, folds,
                                             lambda a, b, s: resample_to_ratio(a, b, 1.0, seed=s),
                                             average_precision_score)
    assert len(scores) == 5
    for (tr, te), u in zip(folds, used):
        assert len(u) > 0 and set(u) <= set(tr) and not set(u) & set(te)
        assert np.all(y[u] == 1)


def test_resampling_before_splitting_inflates_the_score():
    from sklearn.datasets import make_classification
    X, y = make_classification(1500, 8, n_informative=3, n_redundant=0, weights=[0.95], class_sep=0.8,
                               flip_y=0.02, random_state=0)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(X, y))
    mk = lambda: DecisionTreeClassifier(random_state=0)
    rs = lambda a, b, s: resample_to_ratio(a, b, 1.0, seed=s)
    honest, _ = cv_scores_with_resampling(mk, X, y, folds, rs, average_precision_score)
    leaky = cv_scores_resample_first(mk, X, y, 5, rs, average_precision_score)
    assert np.mean(leaky) > np.mean(honest) + 0.3
