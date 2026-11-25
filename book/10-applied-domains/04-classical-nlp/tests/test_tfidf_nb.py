import math
from pathlib import Path

import numpy as np
import pytest
from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

from classical_nlp_solutions import (HAND_DOCS, alpha_sweep, bootstrap_accuracy_ci, char_cosine, char_wb_ngrams,
                                     cv_accuracy, expected_collisions, hand_tfidf, hashing_vectorize,
                                     vetoed_documents)
from tfidf_nb import (MultinomialNaiveBayes, bigram_lm_prob, build_vocabulary, cosine_similarity_rows,
                      count_matrix, inverse_document_frequency, load_reviews, ngrams, tfidf_transform,
                      tokenize, top_terms)

DATA = Path(__file__).resolve().parent.parent / "data" / "reviews.tsv"


@pytest.fixture(scope="module")
def reviews():
    return load_reviews(DATA)


def test_tokenize_matches_sklearn():
    analyzer = CountVectorizer().build_analyzer()
    for s in ["Not good at all; I'd say 2/10.", "Café crème_brûlée 42 x", "", "a b c"]:
        assert tokenize(s) == analyzer(s)


def test_ngrams_match_sklearn():
    analyzer = CountVectorizer(ngram_range=(1, 3)).build_analyzer()
    s = "the battery lasts all day and the screen is bright"
    assert ngrams(tokenize(s), 1, 3) == analyzer(s)
    assert ngrams(["one"], 2, 2) == []


@pytest.mark.parametrize("ngram_range", [(1, 1), (1, 2), (2, 2)])
@pytest.mark.parametrize("sublinear", [False, True])
def test_tfidf_matches_sklearn(reviews, ngram_range, sublinear):
    train_x, _, test_x, _ = reviews
    sk = TfidfVectorizer(ngram_range=ngram_range, sublinear_tf=sublinear).fit(train_x)
    v = build_vocabulary(train_x, ngram_range)
    assert list(sk.get_feature_names_out()) == list(v)
    idf = inverse_document_frequency(count_matrix(train_x, v, ngram_range))
    assert np.allclose(idf, sk.idf_)
    for docs in (train_x, test_x):
        ours = tfidf_transform(count_matrix(docs, v, ngram_range), idf, sublinear_tf=sublinear)
        assert np.abs(ours - sk.transform(docs).toarray()).max() < 1e-12


def test_unsmoothed_idf_and_min_df_match_sklearn(reviews):
    train_x = reviews[0]
    sk = TfidfVectorizer(smooth_idf=False, min_df=2).fit(train_x)
    v = build_vocabulary(train_x, min_df=2)
    assert list(sk.get_feature_names_out()) == list(v)
    idf = inverse_document_frequency(count_matrix(train_x, v), smooth=False)
    assert np.allclose(idf, sk.idf_)


def test_worked_example_numbers():
    docs = ["the cat sat", "the cat ran", "the dog ran fast"]
    v = build_vocabulary(docs)
    X = tfidf_transform(count_matrix(docs, v), inverse_document_frequency(count_matrix(docs, v)))
    assert np.allclose(X[0, [v["cat"], v["sat"], v["the"]]], [0.5478, 0.7203, 0.4254], atol=1e-4)
    assert np.allclose(np.linalg.norm(X, axis=1), 1)
    S = cosine_similarity_rows(X, X)
    assert np.allclose(np.diag(S), 1) and np.allclose(S, S.T)


def test_cosine_matches_sklearn_and_handles_zero_rows():
    from sklearn.metrics.pairwise import cosine_similarity
    rng = np.random.default_rng(0)
    A, B = rng.random((4, 6)), rng.random((3, 6))
    assert np.allclose(cosine_similarity_rows(A, B), cosine_similarity(A, B))
    assert np.all(cosine_similarity_rows(np.zeros((1, 6)), B) == 0)


@pytest.mark.parametrize("alpha", [0.1, 1.0, 3.0])
def test_naive_bayes_matches_sklearn(reviews, alpha):
    train_x, train_y, test_x, _ = reviews
    cv = CountVectorizer().fit(train_x)
    Xtr, Xte = cv.transform(train_x).toarray(), cv.transform(test_x).toarray()
    ours = MultinomialNaiveBayes(alpha).fit(Xtr, train_y)
    sk = MultinomialNB(alpha=alpha).fit(Xtr, train_y)
    assert np.allclose(ours.feature_log_prob_, sk.feature_log_prob_)
    assert np.allclose(ours.class_log_prior_, sk.class_log_prior_)
    assert np.allclose(ours.predict_proba(Xte), sk.predict_proba(Xte))
    assert list(ours.predict(Xte)) == list(sk.predict(Xte))


def test_naive_bayes_probabilities_are_valid_and_stable():
    X = np.array([[500, 0], [0, 500]])
    nb = MultinomialNaiveBayes().fit(X, ["a", "b"])
    p = nb.predict_proba(np.array([[1000, 0]]))
    assert np.all(np.isfinite(p)) and np.isclose(p.sum(), 1) and p[0, 0] > 0.999


def test_top_terms_are_extreme_log_ratios(reviews):
    train_x, train_y = reviews[0], reviews[1]
    v = build_vocabulary(train_x)
    nb = MultinomialNaiveBayes().fit(count_matrix(train_x, v), train_y)
    tt = top_terms(nb, v, k=3)
    ratio = nb.feature_log_prob_[1] - nb.feature_log_prob_[0]
    assert ratio[v[tt["pos"][0]]] == ratio.max() and ratio[v[tt["neg"][0]]] == ratio.min()


def test_bigram_lm_is_a_distribution():
    corpus = [["a", "b"], ["b", "a"], ["a", "a"]]
    vocab = ["a", "b"]
    # Sum P over all sequences of length 0..6 approaches 1 (the rest is longer sequences).
    import itertools
    total = sum(bigram_lm_prob(list(seq), corpus) for n in range(7) for seq in itertools.product(vocab, repeat=n))
    assert 0.95 < total <= 1 + 1e-12
    # Exact value by hand for the empty sentence: P(</s> | <s>) = (0 + 1) / (3 + 3).
    assert math.isclose(bigram_lm_prob([], corpus), 1 / 6)


def test_load_reviews_is_balanced_and_keeps_pairs(reviews):
    train_x, train_y, test_x, test_y = reviews
    assert len(train_x) == 120 and len(test_x) == 40
    assert train_y.count("pos") == 60 and test_y.count("pos") == 20
    assert all(a != b for a, b in zip(test_y[::2], test_y[1::2]))


# Exercises --------------------------------------------------------------------

def test_ex1_hand_tfidf():
    sk = TfidfVectorizer().fit(HAND_DOCS)
    row = dict(zip(sk.get_feature_names_out(), sk.transform(HAND_DOCS).toarray()[2]))
    ours = hand_tfidf()
    assert math.isclose(ours["good"], row["good"]) and math.isclose(ours["battery"], row["battery"])
    assert ours["good"] > ours["battery"]


def test_ex2_bootstrap_and_grouped_cv(reviews):
    lo, hi = bootstrap_accuracy_ci(np.r_[np.ones(30), np.zeros(10)])
    assert lo < 0.7 and hi > 0.85 and lo < 0.75 < hi
    assert bootstrap_accuracy_ci(np.ones(10)) == (1.0, 1.0)
    texts = reviews[0] + reviews[2]
    labels = reviews[1] + reviews[3]
    grouped = cv_accuracy(texts, labels)
    assert len(grouped) == 5 and 0.65 < grouped.mean() < 0.85
    # Splitting pairs across folds puts each test review's twin, with the opposite
    # label, into training: accuracy drops below chance.
    y = np.asarray(labels)
    accs = []
    for f in range(5):
        test = np.arange(len(texts)) % 5 == f
        tr = [t for t, m in zip(texts, test) if not m]
        te = [t for t, m in zip(texts, test) if m]
        v = build_vocabulary(tr)
        nb = MultinomialNaiveBayes().fit(count_matrix(tr, v), y[~test])
        accs.append((nb.predict(count_matrix(te, v)) == y[test]).mean())
    assert np.mean(accs) < 0.45


def test_ex3_char_ngrams_match_sklearn():
    analyzer = CountVectorizer(analyzer="char_wb", ngram_range=(2, 4)).build_analyzer()
    for s in ["I am  ok battery", "The Battery DIES.", "a  b\tc", "x", ""]:
        assert char_wb_ngrams(s) == analyzer(s)
    assert char_cosine("battery", "battrey") > 0.4
    assert char_cosine("battery", "screen") == 0


def test_ex4_hashing_matches_sklearn(reviews):
    docs = reviews[0] + reviews[2]
    for n in (2 ** 4, 2 ** 10):
        H = HashingVectorizer(n_features=n).transform(docs).toarray()
        assert np.abs(H - hashing_vectorize(docs, n)).max() < 1e-12
    assert expected_collisions(1, 10) == 0
    # Simulation check of the collision formula.
    rng = np.random.default_rng(0)
    sims = []
    for _ in range(2000):
        cols = rng.integers(0, 1024, size=488)
        _, inv, cnt = np.unique(cols, return_inverse=True, return_counts=True)
        sims.append((cnt[inv] > 1).sum())
    assert abs(np.mean(sims) - expected_collisions(488, 1024)) < 2


def test_ex5_smoothing(reviews):
    train_x, train_y, test_x, _ = reviews
    v = build_vocabulary(train_x)
    n_vetoed = vetoed_documents(count_matrix(train_x, v), train_y, count_matrix(test_x, v))
    assert 0 < n_vetoed < len(test_x)
    sweep = alpha_sweep(train_x + test_x, train_y + reviews[3], [0.1, 1.0, 5.0])
    assert sweep[5.0] < sweep[0.1]
