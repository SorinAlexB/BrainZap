import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import permutation_test_score

from target_shuffle import best_of, cv_accuracy, empirical_p, fold_ids, random_subsets, shuffle_null


def noise(seed, n=100, d=40):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, d)), rng.integers(0, 2, n)


def test_best_of_200_noise_models_beats_chance_by_a_margin():
    margins = []
    for seed in range(5):
        X, y = noise(seed)
        best, _, scores = best_of(X, y, random_subsets(40, 3, 200, seed), fold_ids(100, 5, seed))
        margins.append(best - scores.mean())
        assert abs(scores.mean() - 0.5) < 0.05          # a typical candidate is at chance (CV on noise leans slightly below)
    assert min(margins) > 0.08


def test_best_of_one_is_not_biased():
    gaps = [cv_accuracy(*noise(s), (0, 1, 2), fold_ids(100, 5, s)) - 0.5 for s in range(60)]
    assert abs(np.mean(gaps)) < 0.02


def test_whole_search_shuffle_p_is_not_small_on_noise():
    small = 0
    for seed in range(20):
        X, y = noise(seed, 80, 30)
        subs, folds = random_subsets(30, 3, 40, seed), fold_ids(80, 5, seed)
        obs = best_of(X, y, subs, folds)[0]
        small += empirical_p(obs, shuffle_null(X, y, subs, folds, 40, seed)) < 0.05
    assert small <= 3                                   # roughly 5% of 20 on a valid test


def test_whole_search_shuffle_p_small_on_real_signal():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 30))
    y = (X[:, 5] + 0.5 * rng.normal(size=120) > 0).astype(int)
    subs, folds = [(5, 1, 2)] + random_subsets(30, 3, 39, 0), fold_ids(120, 5, 0)
    obs, cols, _ = best_of(X, y, subs, folds)
    assert 5 in cols and empirical_p(obs, shuffle_null(X, y, subs, folds, 99, 0)) < 0.02


def test_permutation_test_score_noise_vs_signal():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(150, 5))
    y_noise = rng.integers(0, 2, 150)
    y_sig = (X[:, 0] > 0).astype(int)
    clf = LogisticRegression()
    _, _, p_noise = permutation_test_score(clf, X, y_noise, cv=5, n_permutations=60, random_state=0)
    _, _, p_sig = permutation_test_score(clf, X, y_sig, cv=5, n_permutations=60, random_state=0)
    assert p_noise > 0.05 and p_sig < 0.05


def test_empirical_p_bounds():
    null = np.array([0.5, 0.52, 0.55])
    assert empirical_p(0.9, null) == 0.25
    assert empirical_p(0.0, null) == 1.0
