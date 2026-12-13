import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB as SkBernoulli
from sklearn.naive_bayes import GaussianNB as SkGaussian
from sklearn.naive_bayes import MultinomialNB as SkMultinomial
from scipy.special import logsumexp as sp_logsumexp

from naive_bayes_scratch import (BernoulliNB, GaussianNB, MultinomialNB, count_matrix, log_loss,
                                 logsumexp, make_topic_corpus, tokenize)
from nb_solutions import (SPAM_DOCS, SPAM_LABELS, best_alpha, binary_log_odds_weights,
                          fitted_boundary_1d, gaussian_boundary_1d, parameter_count,
                          spam_posterior)


@pytest.fixture(scope="module")
def corpus():
    X, y = make_topic_corpus(400, vocab_size=80, n_topics=3, doc_len=12, concentration=0.5, seed=3)
    return train_test_split(X, y, test_size=0.4, random_state=0)


def test_logsumexp_matches_scipy_and_survives_extremes():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(5, 4)) * 50
    assert np.allclose(logsumexp(a, axis=1), sp_logsumexp(a, axis=1))
    assert np.isclose(logsumexp(np.array([-1e5, -1e5 - 1.0])), -1e5 + np.log1p(np.exp(-1.0)))
    assert logsumexp(np.array([-np.inf, -np.inf])) == -np.inf


@pytest.mark.parametrize("loader", [load_iris, load_wine, load_breast_cancer])
def test_gaussian_matches_sklearn(loader):
    X, y = loader(return_X_y=True)
    ours, sk = GaussianNB().fit(X, y), SkGaussian().fit(X, y)
    assert np.allclose(ours.theta_, sk.theta_)
    assert np.allclose(ours.var_, sk.var_)
    assert np.allclose(ours.predict_proba(X), sk.predict_proba(X), atol=1e-10)
    assert np.array_equal(ours.predict(X), sk.predict(X))


def test_gaussian_probabilities_sum_to_one_and_no_underflow():
    X, y = load_breast_cancer(return_X_y=True)
    p = GaussianNB().fit(X, y).predict_proba(X)
    assert np.allclose(p.sum(axis=1), 1.0)
    big = GaussianNB().fit(np.tile(X, (1, 20)), y)
    pb = big.predict_proba(np.tile(X, (1, 20)))
    assert np.all(np.isfinite(pb)) and np.allclose(pb.sum(axis=1), 1.0)


def test_gaussian_constant_feature_does_not_blow_up():
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.normal(size=60), np.ones(60)])
    y = (X[:, 0] > 0).astype(int)
    p = GaussianNB().fit(X, y).predict_proba(X)
    assert np.all(np.isfinite(p))


def test_gaussian_partial_fit_equals_fit():
    X, y = load_breast_cancer(return_X_y=True)
    batched = GaussianNB(var_smoothing=0.0)
    for chunk in np.array_split(np.arange(len(y)), 7):
        batched.partial_fit(X[chunk], y[chunk], classes=[0, 1])
    full = GaussianNB(var_smoothing=0.0).fit(X, y)
    assert np.allclose(batched.theta_, full.theta_)
    assert np.allclose(batched.var_, full.var_)
    assert np.allclose(batched.class_log_prior_, full.class_log_prior_)


@pytest.mark.parametrize("alpha", [0.1, 1.0, 5.0])
def test_multinomial_matches_sklearn(corpus, alpha):
    Xtr, Xte, ytr, yte = corpus
    ours, sk = MultinomialNB(alpha).fit(Xtr, ytr), SkMultinomial(alpha=alpha).fit(Xtr, ytr)
    assert np.allclose(ours.feature_log_prob_, sk.feature_log_prob_)
    assert np.allclose(ours.class_log_prior_, sk.class_log_prior_)
    assert np.allclose(ours.predict_proba(Xte), sk.predict_proba(Xte), atol=1e-10)


def test_multinomial_rejects_negative_counts():
    with pytest.raises(ValueError):
        MultinomialNB().fit(np.array([[1.0, -1.0]]), np.array([0]))


def test_multinomial_without_smoothing_vetoes_unseen_word():
    X, vocab = count_matrix(SPAM_DOCS)
    m = MultinomialNB(0).fit(X, SPAM_LABELS)
    q, _ = count_matrix(["free lunch"], vocab)
    assert np.all(np.isneginf(m.joint_log_likelihood(q)))
    ok, _ = count_matrix(["free money"], vocab)
    assert m.predict(ok)[0] == "spam"


def test_multinomial_linear_form_reproduces_scores(corpus):
    Xtr, Xte, ytr, _ = corpus
    m = MultinomialNB(1.0).fit(Xtr, ytr)
    W, b = m.linear_form()
    assert np.allclose(Xte @ W.T + b, m.joint_log_likelihood(Xte))


def test_bernoulli_matches_sklearn(corpus):
    Xtr, Xte, ytr, _ = corpus
    ours, sk = BernoulliNB(1.0).fit(Xtr, ytr), SkBernoulli(alpha=1.0).fit(Xtr, ytr)
    assert np.allclose(ours.predict_proba(Xte), sk.predict_proba(Xte), atol=1e-10)


def test_smoothing_matches_dirichlet_posterior_mean():
    X = np.array([[3.0, 0.0, 1.0], [2.0, 0.0, 0.0]])
    m = MultinomialNB(1.0).fit(X, np.array([0, 0]))
    counts = np.array([5.0, 0.0, 1.0])
    assert np.allclose(np.exp(m.feature_log_prob_[0]), (counts + 1) / (counts.sum() + 3))
    assert np.isclose(np.exp(m.feature_log_prob_[0]).sum(), 1.0)


def test_tokenize_and_count_matrix_unknown_words_ignored():
    assert tokenize("Free MONEY, now!") == ["free", "money", "now"]
    X, vocab = count_matrix(["a b b"], vocabulary=["b", "c"])
    assert X.tolist() == [[2.0, 0.0]]


def test_topic_corpus_is_reproducible_and_counts_sum_to_length():
    X1, y1 = make_topic_corpus(50, seed=5)
    X2, y2 = make_topic_corpus(50, seed=5)
    assert np.array_equal(X1, X2) and np.array_equal(y1, y2)
    assert np.all(X1.sum(axis=1) == 40)


def test_log_loss_matches_sklearn():
    from sklearn.metrics import log_loss as sk_log_loss
    X, y = load_wine(return_X_y=True)
    g = GaussianNB().fit(X, y)
    p = g.predict_proba(X)
    assert np.isclose(log_loss(y, p, g.classes_), sk_log_loss(y, p))


def test_duplicating_features_scales_evidence_exactly():
    X, y = load_breast_cancer(return_X_y=True)
    one = GaussianNB().fit(X, y)
    three = GaussianNB().fit(np.tile(X, (1, 3)), y)
    prior = one.class_log_prior_[1] - one.class_log_prior_[0]
    l1, l3 = one.predict_log_proba(X), three.predict_log_proba(np.tile(X, (1, 3)))
    e1 = l1[:, 1] - l1[:, 0] - prior
    e3 = l3[:, 1] - l3[:, 0] - prior
    assert np.allclose(e3, 3 * e1, atol=1e-8)


# ----------------------------------------------------------------- exercises

def test_exercise1_spam_posterior():
    assert np.isclose(spam_posterior("free money now", 1.0), 27 / 29)
    assert np.isclose(spam_posterior("win free prize", 1.0), 18 / 19)
    assert np.isclose(spam_posterior("win free prize", 0.5), 75 / 76)


def test_exercise2_parameter_count_matches_fitted_arrays():
    X, y = load_iris(return_X_y=True)
    g = GaussianNB().fit(X, y)
    assert parameter_count("gaussian", 3, 4) == g.theta_.size + g.var_.size + 2
    Xc, yc = make_topic_corpus(100, vocab_size=30, seed=0)
    m = MultinomialNB().fit(Xc, yc)
    assert parameter_count("multinomial", 3, 30) == m.feature_log_prob_.size - 3 + 2
    assert parameter_count("full_binary_joint", 2, 10) == 1 + 2 * 1023
    assert parameter_count("bernoulli", 2, 10) == 21


def test_exercise3_binary_log_odds_weights(corpus):
    Xtr, Xte, ytr, yte = corpus
    keep = ytr < 2
    m = MultinomialNB(1.0).fit(Xtr[keep], ytr[keep])
    w, b = binary_log_odds_weights(m)
    p1 = 1 / (1 + np.exp(-(Xte @ w + b)))
    assert np.allclose(p1, m.predict_proba(Xte)[:, 1])
    with pytest.raises(ValueError):
        binary_log_odds_weights(MultinomialNB().fit(Xtr, ytr))


def test_exercise4_best_alpha_agrees_with_sklearn_grid(corpus):
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    Xtr, _, ytr, _ = corpus
    alphas = [0.01, 0.1, 1.0, 10.0]
    best, scores = best_alpha(Xtr, ytr, alphas, n_splits=5, seed=0)
    gs = GridSearchCV(SkMultinomial(), {"alpha": alphas},
                      cv=StratifiedKFold(5, shuffle=True, random_state=0)).fit(Xtr, ytr)
    assert np.allclose([scores[a] for a in alphas], gs.cv_results_["mean_test_score"])
    assert best == gs.best_params_["alpha"]


@pytest.mark.parametrize("pi0", [0.5, 0.8])
def test_exercise5_boundary_formula(pi0):
    exact = gaussian_boundary_1d(-1.0, 2.0, 1.5, pi0)
    fitted = fitted_boundary_1d(-1.0, 2.0, 1.5, pi0)
    assert abs(exact - fitted) < 0.05
    assert np.isclose(gaussian_boundary_1d(-1.0, 2.0, 1.5, 0.5), 0.5)
