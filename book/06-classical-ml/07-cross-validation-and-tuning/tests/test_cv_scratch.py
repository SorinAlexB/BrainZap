import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.model_selection import (GridSearchCV, GroupKFold, KFold, LeaveOneOut, StratifiedKFold,
                                     TimeSeriesSplit, cross_val_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cv_scratch import (ColumnSubsetClassifier, cross_val_scores, cv_with_selection, fold_sizes,
                        kfold_indices, loocv_mse_linear, nested_cv, one_standard_error_choice,
                        param_grid, prob_random_search_hits, sample_params, search,
                        stratified_kfold_indices, summarize, top_k_by_correlation)
from cv_tuning_solutions import (count_fits, expanding_window_splits, group_kfold_indices,
                                 paired_fold_difference, winners_curse_exact, winners_curse_simulated)


def neg_mse(a, b):
    return -mean_squared_error(a, b)


def _same_folds(ours, theirs):
    theirs = list(theirs)
    return len(ours) == len(theirs) and all(
        np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) for a, b in zip(ours, theirs))


@pytest.mark.parametrize("n,k", [(10, 3), (11, 5), (442, 5), (7, 7)])
def test_kfold_matches_sklearn_unshuffled(n, k):
    assert _same_folds(kfold_indices(n, k), KFold(k).split(np.zeros(n)))
    assert sum(fold_sizes(n, k)) == n and max(fold_sizes(n, k)) - min(fold_sizes(n, k)) <= 1


def test_shuffled_kfold_is_a_partition():
    folds = kfold_indices(103, 4, shuffle=True, seed=3)
    tests = np.concatenate([te for _, te in folds])
    assert np.array_equal(np.sort(tests), np.arange(103))
    for tr, te in folds:
        assert len(np.intersect1d(tr, te)) == 0 and len(tr) + len(te) == 103
    assert not _same_folds(folds, kfold_indices(103, 4))


def test_fold_sizes_rejects_bad_k():
    with pytest.raises(ValueError):
        fold_sizes(5, 1)
    with pytest.raises(ValueError):
        fold_sizes(3, 4)


@pytest.mark.parametrize("seed", range(5))
def test_stratified_matches_sklearn_unshuffled(seed):
    rng = np.random.default_rng(seed)
    y = rng.choice(np.array(["a", "b", "c"]), size=60, p=[0.5, 0.3, 0.2])
    assert _same_folds(stratified_kfold_indices(y, 4), StratifiedKFold(4).split(np.zeros(60), y))


def test_stratified_balance_when_shuffled():
    _, y = load_breast_cancer(return_X_y=True)
    folds = stratified_kfold_indices(y, 5, shuffle=True, seed=0)
    counts = [np.bincount(y[te]) for _, te in folds]
    assert np.ptp([c[0] for c in counts]) <= 1 and np.ptp([c[1] for c in counts]) <= 1
    assert np.array_equal(np.sort(np.concatenate([te for _, te in folds])), np.arange(len(y)))


def test_cross_val_scores_equal_sklearn():
    X, y = load_diabetes(return_X_y=True)
    folds = kfold_indices(len(y), 5, shuffle=True, seed=1)
    ours = cross_val_scores(LinearRegression(), X, y, folds, mean_squared_error)
    theirs = -cross_val_score(LinearRegression(), X, y, cv=folds, scoring="neg_mean_squared_error")
    np.testing.assert_allclose(ours, theirs, rtol=1e-12)
    mean, se = summarize(ours)
    assert mean == pytest.approx(ours.mean()) and se == pytest.approx(ours.std(ddof=1) / np.sqrt(5))


def test_loocv_shortcut_equals_brute_force():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 3))
    y = X @ np.array([1.0, -2.0, 0.5]) + rng.normal(size=40)
    brute = -cross_val_score(LinearRegression(), X, y, cv=LeaveOneOut(), scoring="neg_mean_squared_error").mean()
    assert loocv_mse_linear(X, y) == pytest.approx(brute, rel=1e-10)


def test_top_k_by_correlation_matches_f_classif():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(60, 200))
    y = rng.integers(0, 2, 60)
    ours = top_k_by_correlation(X, y, 15)
    theirs = np.sort(SelectKBest(f_classif, k=15).fit(X, y).get_support(indices=True))
    assert np.array_equal(ours, theirs)


def test_leakage_inflates_and_pipeline_matches_honest_version():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 2000))
    y = rng.permutation(np.repeat([0, 1], 25))
    folds = stratified_kfold_indices(y, 5, shuffle=True, seed=0)
    leaky = cv_with_selection(LogisticRegression(), X, y, folds, 50, accuracy_score, inside=False)
    honest = cv_with_selection(LogisticRegression(), X, y, folds, 50, accuracy_score, inside=True)
    assert leaky.mean() > 0.9 and honest.mean() < 0.75
    pipe = make_pipeline(SelectKBest(f_classif, k=50), LogisticRegression())
    np.testing.assert_allclose(honest, cross_val_score(pipe, X, y, cv=folds))


def test_param_grid_and_search_match_gridsearchcv():
    X, y = load_diabetes(return_X_y=True)
    pipe = make_pipeline(StandardScaler(), Ridge())
    grid = {"ridge__alpha": [0.1, 1, 10, 100], "ridge__fit_intercept": [True, False]}
    cands = param_grid(grid)
    assert len(cands) == 8 and cands[0] == {"ridge__alpha": 0.1, "ridge__fit_intercept": True}
    folds = kfold_indices(len(y), 4, shuffle=True, seed=0)
    res = search(pipe, cands, X, y, folds, neg_mse)
    gs = GridSearchCV(pipe, grid, cv=folds, scoring="neg_mean_squared_error").fit(X, y)
    assert res[0]["params"] == gs.best_params_
    table = {tuple(sorted(r["params"].items())): r["mean"] for r in res}
    for p, s in zip(gs.cv_results_["params"], gs.cv_results_["mean_test_score"]):
        assert table[tuple(sorted(p.items()))] == pytest.approx(s, rel=1e-12)
    assert all(res[i]["mean"] >= res[i + 1]["mean"] for i in range(len(res) - 1))


def test_one_standard_error_rule():
    results = [{"params": {"a": 1}, "mean": 0.90, "se": 0.02},
               {"params": {"a": 10}, "mean": 0.885, "se": 0.02},
               {"params": {"a": 100}, "mean": 0.85, "se": 0.02}]
    assert one_standard_error_choice(results, lambda p: p["a"])["params"] == {"a": 10}


def test_sample_params_reproducible_and_in_range():
    space = {"alpha": lambda g: float(10 ** g.uniform(-3, 3)), "deg": lambda g: int(g.integers(1, 4))}
    a, b = sample_params(space, 50, seed=4), sample_params(space, 50, seed=4)
    assert a == b
    assert all(1e-3 <= s["alpha"] <= 1e3 and s["deg"] in (1, 2, 3) for s in a)
    assert prob_random_search_hits(0.05, 60) == pytest.approx(1 - 0.95 ** 60)


def test_nested_cv_is_near_chance_on_noise_while_best_flat_score_is_optimistic():
    rng = np.random.default_rng(1)
    X, y = rng.normal(size=(80, 30)), rng.integers(0, 2, 80)
    cands = [{"columns": tuple(sorted(rng.choice(30, 3, replace=False).tolist()))} for _ in range(50)]
    flat = search(ColumnSubsetClassifier(), cands, X, y, stratified_kfold_indices(y, 5, True, 0), accuracy_score)
    outer, chosen = nested_cv(ColumnSubsetClassifier(), cands, X, y, stratified_kfold_indices(y, 5, True, 1), 5,
                              accuracy_score)
    assert len(outer) == 5 and len(chosen) == 5
    assert flat[0]["mean"] > outer.mean()
    assert abs(outer.mean() - 0.5) < 0.15


def test_count_fits():
    assert count_fits(20, 5) == 101
    assert count_fits(20, 5, outer_folds=5) == 505
    assert count_fits(18, 5, refit=False) == 90


@pytest.mark.parametrize("seed", range(4))
def test_group_kfold_matches_sklearn(seed):
    rng = np.random.default_rng(seed)
    groups = rng.integers(0, 15, size=80)
    ours = group_kfold_indices(groups, 4)
    theirs = GroupKFold(4).split(np.zeros(80), groups=groups)
    assert _same_folds(ours, theirs)
    for tr, te in ours:
        assert not set(groups[tr]) & set(groups[te])


@pytest.mark.parametrize("n,s,t", [(12, 3, None), (100, 5, None), (50, 4, 7)])
def test_expanding_window_matches_timeseriessplit(n, s, t):
    ours = expanding_window_splits(n, s, t)
    assert _same_folds(ours, TimeSeriesSplit(s, test_size=t).split(np.zeros(n)))
    assert all(tr.max() < te.min() for tr, te in ours)


def test_paired_difference_has_smaller_se():
    X, y = load_diabetes(return_X_y=True)
    folds = kfold_indices(len(y), 10, shuffle=True, seed=0)
    a = cross_val_scores(make_pipeline(StandardScaler(), LinearRegression()), X, y, folds, mean_squared_error)
    b = cross_val_scores(make_pipeline(StandardScaler(), Ridge(alpha=10)), X, y, folds, mean_squared_error)
    mean, se_p, se_u = paired_fold_difference(a, b)
    assert mean == pytest.approx(a.mean() - b.mean())
    assert se_p < se_u / 3


def test_winners_curse_exact_vs_simulated():
    assert winners_curse_exact(1, 200, 0.8) == pytest.approx(0.0, abs=1e-12)
    vals = [winners_curse_exact(m, 200, 0.8) for m in (1, 10, 100, 1000)]
    assert all(x < y for x, y in zip(vals, vals[1:]))
    assert winners_curse_exact(100, 2000, 0.8) < winners_curse_exact(100, 200, 0.8) / 2
    sim = winners_curse_simulated(10, 200, 0.8, reps=20_000, seed=0)
    assert sim == pytest.approx(vals[1], abs=0.001)
