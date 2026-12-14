import numpy as np
from sklearn.datasets import load_iris, load_wine
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.model_selection import cross_val_score

from discriminant_scratch import (agreement, ascii_regions, discriminant_scores, fisher_direction_two_class,
                                  fisher_directions, fisher_ratio, grid_points, lda_fit, make_two_gaussians,
                                  predict, predict_proba, qda_fit, scatter_matrices)
from discriminant_solutions import gaussian_naive_bayes_scores, lda_boundary_normal, shrunk_covariance_lda


def test_lda_matches_sklearn_probabilities_and_predictions():
    for X, y in (load_iris(return_X_y=True), load_wine(return_X_y=True)):
        m = lda_fit(X, y, unbiased=False)
        sk = LinearDiscriminantAnalysis(solver="lsqr").fit(X, y)
        assert np.abs(predict_proba(m, X) - sk.predict_proba(X)).max() < 1e-6
        assert np.array_equal(predict(m, X), sk.predict(X))


def test_qda_matches_sklearn():
    X, y = load_iris(return_X_y=True)
    m = qda_fit(X, y, unbiased=False)
    sk = QuadraticDiscriminantAnalysis().fit(X, y)
    assert np.abs(predict_proba(m, X) - sk.predict_proba(X)).max() < 1e-6
    assert np.array_equal(predict(m, X), sk.predict(X))


def test_unbiased_and_ml_covariances_differ_by_n_over_n_minus_k():
    X, y = load_iris(return_X_y=True)
    a, b = lda_fit(X, y).covariances, lda_fit(X, y, unbiased=False).covariances
    assert np.allclose(b, a * (150 - 3) / 150)


def test_posteriors_sum_to_one_and_follow_bayes_rule():
    X, y = load_iris(return_X_y=True)
    m = lda_fit(X, y)
    P = predict_proba(m, X)
    assert np.allclose(P.sum(axis=1), 1)
    # shifting every score by a constant does not change the posterior
    s = discriminant_scores(m, X)
    e = np.exp(s - 5)
    assert np.allclose(e / e.sum(axis=1, keepdims=True), P)


def test_fisher_direction_parallel_to_sklearn_coef_for_two_classes():
    X, y = load_iris(return_X_y=True)
    X2, y2 = X[y > 0], y[y > 0]
    w = fisher_direction_two_class(X2, y2)
    c = LinearDiscriminantAnalysis().fit(X2, y2).coef_[0]
    assert abs(abs(w @ c) / np.linalg.norm(c) - 1) < 1e-8


def test_fisher_direction_maximises_the_ratio():
    X, y = make_two_gaussians(300, 2.0, 1.0, 2, 0)
    w = fisher_direction_two_class(X, y)
    best = fisher_ratio(w, X, y)
    rng = np.random.default_rng(0)
    for _ in range(200):
        assert fisher_ratio(rng.normal(size=2), X, y) <= best + 1e-9


def test_fisher_matches_gaussian_lda_direction_for_two_classes():
    X, y = make_two_gaussians(500, 2.0, 1.0, 2, 1)
    m = lda_fit(X, y)
    normal = np.linalg.solve(m.covariances, m.means[1] - m.means[0])
    w = fisher_direction_two_class(X, y)
    assert abs(abs(w @ normal) / np.linalg.norm(normal) - 1) < 1e-8


def test_k_minus_one_components_and_transform_agree_with_sklearn():
    X, y = load_iris(return_X_y=True)
    vals, V = fisher_directions(X, y)
    assert V.shape == (4, 2) and vals[0] > vals[1] > 0
    sk = LinearDiscriminantAnalysis(solver="eigen").fit(X, y)
    Z, Zs = X @ V, sk.transform(X)
    for i in range(2):
        assert abs(np.corrcoef(Z[:, i], Zs[:, i])[0, 1]) > 0.9999
    SW, SB = scatter_matrices(X, y)
    assert np.allclose(SW + SB, np.cov(X, rowvar=False, ddof=0) * len(X))   # total = within + between


def test_qda_beats_lda_with_unequal_covariances_and_lda_ties_with_equal():
    gap_unequal, gap_equal = [], []
    for s in range(8):
        for ratio, store in ((2.5, gap_unequal), (1.0, gap_equal)):
            X, y = make_two_gaussians(300, 2.0, ratio, 2, s)
            lda = cross_val_score(LinearDiscriminantAnalysis(), X, y, cv=5).mean()
            qda = cross_val_score(QuadraticDiscriminantAnalysis(), X, y, cv=5).mean()
            store.append(qda - lda)
    assert np.mean(gap_unequal) > 0.03
    assert np.mean(gap_equal) < 0.01


def test_lda_and_logistic_regression_agree_on_most_grid_points_for_shared_covariance():
    from sklearn.linear_model import LogisticRegression
    X, y = make_two_gaussians(800, 2.0, 1.0, 2, 0)
    pts, _, _ = grid_points(X, 40, 0.0)
    a = predict(lda_fit(X, y), pts)
    b = LogisticRegression().fit(X, y).predict(pts)
    assert agreement(a, b) > 0.95


def test_ascii_regions_shape():
    pred = np.zeros(40 * 40, int)
    pred[::2] = 1
    pic = ascii_regions(pred, 40)
    assert set(pic) <= {".", "#", "\n"} and len(pic.split("\n")[0]) == len(range(0, 40, 3))


def test_solutions_boundary_normal_and_naive_bayes_and_shrinkage():
    X, y = make_two_gaussians(300, 2.0, 1.0, 2, 3)
    m = lda_fit(X, y)
    w = lda_boundary_normal(m)
    s = discriminant_scores(m, X)
    assert np.std(s[:, 1] - s[:, 0] - X @ w) < 1e-9          # the score difference is X @ w plus a constant
    from sklearn.naive_bayes import GaussianNB
    nb = GaussianNB(var_smoothing=0.0).fit(X, y)
    ours = gaussian_naive_bayes_scores(X, y, X)
    assert np.array_equal(ours.argmax(axis=1), nb.predict(X))
    assert np.allclose(shrunk_covariance_lda(X, y, 0.0).covariances, m.covariances)
    S1 = shrunk_covariance_lda(X, y, 1.0).covariances
    assert np.allclose(S1, np.eye(2) * np.trace(m.covariances) / 2)
