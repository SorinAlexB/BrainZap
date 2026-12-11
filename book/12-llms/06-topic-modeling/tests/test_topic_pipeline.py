import math

import numpy as np
import pytest
import torch
from scipy.sparse import csr_matrix
from sklearn.cluster import KMeans
from sklearn.decomposition import LatentDirichletAllocation, PCA
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import adjusted_rand_score

from topic_pipeline import (DATA_FILE, STOP_WORDS, GibbsLDA, class_counts, ctfidf, dominant_topic, embed_documents,
                            load_corpus, make_corpus, match_topics, npmi_coherence, split_sentences, top_words,
                            topic_purity)
from topic_solutions import (assign_outliers, best_tau, ctfidf_loops, gibbs_conditional, matched_mae, soft_topics,
                             train_perplexity, unigram_perplexity)


@pytest.fixture(scope="module")
def small():
    c = make_corpus(n_docs=80, alpha=0.05, seed=3)
    cv = CountVectorizer(stop_words=STOP_WORDS)
    X = cv.fit_transform(c["docs"])
    vocab = np.array(cv.get_feature_names_out())
    index = {w: i for i, w in enumerate(vocab)}
    ids = [[index[w] for w in cv.build_analyzer()(d) if w in index] for d in c["docs"]]
    return c, cv, X, vocab, index, ids


def test_bundled_corpus_matches_generator():
    data = load_corpus()
    again = make_corpus(seed=0)
    assert data["docs"] == again["docs"]
    assert np.allclose(data["theta"], again["theta"])
    assert DATA_FILE.stat().st_size < 1_000_000


def test_corpus_theta_are_proportions_and_docs_have_8_sentences():
    c = make_corpus(n_docs=30, seed=1)
    th = np.array(c["theta"])
    assert th.shape == (30, 4) and np.allclose(th.sum(1), 1)
    assert all(len(split_sentences(d)) == 8 for d in c["docs"])


def test_alpha_controls_purity():
    low = np.array(make_corpus(60, alpha=0.02, seed=0)["theta"]).max(1).mean()
    high = np.array(make_corpus(60, alpha=2.0, seed=0)["theta"]).max(1).mean()
    assert low > 0.9 > 0.6 > high - 0.1 and low > high + 0.2


def test_ctfidf_matches_loops_and_formula():
    counts = np.array([[4, 1, 0], [0, 1, 6]])
    W = ctfidf(counts)
    assert np.allclose(W, np.array(ctfidf_loops(counts.tolist())))
    f, A = counts.sum(0), counts.sum(1).mean()
    assert W[0, 0] == pytest.approx(4 * math.log(1 + A / f[0]))
    assert W[0, 2] == 0 and W[1, 0] == 0


def test_ctfidf_shared_word_weighs_less_than_exclusive_word_with_same_count():
    counts = np.array([[10, 10], [10, 0]])           # word 0 used by both clusters, word 1 only by cluster 0
    W = ctfidf(counts)
    assert W[0, 1] > W[0, 0]


def test_class_counts_skips_noise_and_sums():
    X = csr_matrix(np.array([[1, 0], [2, 1], [0, 5], [9, 9]]))
    out = class_counts(X, np.array([0, 0, 1, -1]))
    assert out.tolist() == [[3, 1], [0, 5]]


def test_gibbs_counts_stay_consistent_and_likelihood_rises(small):
    _, _, _, vocab, _, ids = small
    g = GibbsLDA(4, seed=0).fit(ids, len(vocab), sweeps=15)
    n_tokens = sum(len(d) for d in ids)
    assert g.n_dk.sum() == g.n_kw.sum() == g.n_k.sum() == n_tokens
    assert np.allclose(g.n_kw.sum(1), g.n_k) and (g.n_dk >= 0).all() and (g.n_kw >= 0).all()
    assert g.log_likelihood_trace[-1] > g.log_likelihood_trace[0] + 1000
    assert np.allclose(g.phi.sum(1), 1) and np.allclose(g.theta.sum(1), 1)


def test_gibbs_counts_match_recount_from_assignments(small):
    _, _, _, vocab, _, ids = small
    g = GibbsLDA(3, seed=1).fit(ids, len(vocab), sweeps=3)
    n_dk = np.zeros_like(g.n_dk)
    n_kw = np.zeros_like(g.n_kw)
    for d, (doc, zs) in enumerate(zip(ids, g.z)):
        for w, k in zip(doc, zs):
            n_dk[d, k] += 1
            n_kw[k, w] += 1
    assert np.array_equal(n_dk, g.n_dk) and np.array_equal(n_kw, g.n_kw)


def test_gibbs_recovers_the_four_topics_and_agrees_with_sklearn(small):
    c, _, X, vocab, _, ids = small
    g = GibbsLDA(4, seed=0).fit(ids, len(vocab), sweeps=40)
    for words in top_words(g.phi, vocab, 8):
        assert topic_purity(words) == 1.0
    lda = LatentDirichletAllocation(4, doc_topic_prior=0.3, topic_word_prior=0.1, learning_method="batch",
                                    max_iter=30, random_state=0).fit(X)
    P, Q = g.phi, lda.components_ / lda.components_.sum(1, keepdims=True)
    sim = (P / np.linalg.norm(P, axis=1, keepdims=True)) @ (Q / np.linalg.norm(Q, axis=1, keepdims=True)).T
    assert sim[np.arange(4), match_topics(sim)].min() > 0.95
    dom = dominant_topic(c["theta"])
    assert adjusted_rand_score(dom, g.theta.argmax(1)) > 0.9


def test_gibbs_conditional():
    p = gibbs_conditional([4, 0, 1], [3, 1, 0], [30, 20, 10], 0.5, 0.1, 10)
    raw = np.array([(4.5) * 3.1 / 31, 0.5 * 1.1 / 21, 1.5 * 0.1 / 11])
    assert np.allclose(p, raw / raw.sum()) and p.sum() == pytest.approx(1) and p[1] > 0


def test_perplexity_of_topics_beats_unigram(small):
    _, _, _, vocab, _, ids = small
    g = GibbsLDA(4, seed=0).fit(ids, len(vocab), sweeps=30)
    assert train_perplexity(g.theta, g.phi, ids) < 0.7 * unigram_perplexity(ids, len(vocab))


def test_npmi_by_hand():
    X = csr_matrix(np.array([[1, 1, 0], [1, 1, 0], [0, 0, 1], [0, 1, 1]]))
    index = {"a": 0, "b": 1, "c": 2}
    pab, pa, pb = 2 / 4, 2 / 4, 3 / 4
    assert npmi_coherence(["a", "b"], X, index) == pytest.approx(math.log(pab / (pa * pb)) / -math.log(pab))
    assert npmi_coherence(["a", "c"], X, index) == -1.0          # never co-occur
    assert npmi_coherence(["a", "b", "c"], X, index) == pytest.approx(
        np.mean([npmi_coherence(["a", "b"], X, index), -1.0, npmi_coherence(["b", "c"], X, index)]))


def test_topic_purity_and_top_words():
    assert topic_purity(["soup", "bread", "pan", "team"]) == 0.75
    assert top_words(np.array([[0.1, 0.9, 0.5]]), np.array(["x", "y", "z"]), 2) == [["y", "z"]]


def test_match_topics_is_a_permutation():
    sim = np.array([[0.1, 0.9, 0.0], [0.8, 0.1, 0.0], [0.0, 0.2, 0.7]])
    assert match_topics(sim).tolist() == [1, 0, 2]


def test_embed_documents_unit_norm():
    from contrastive_embed import BertConfig, Encoder, SentenceEncoder, WordVocab
    vocab = WordVocab()
    cfg = BertConfig(vocab_size=len(vocab), max_len=12, d_model=16, n_heads=2, n_layers=1)
    torch.manual_seed(0)
    m = SentenceEncoder(Encoder(cfg))
    docs = make_corpus(5, seed=0)["docs"]
    E = embed_documents(m, vocab, docs)
    assert E.shape == (5, 16) and np.allclose(np.linalg.norm(E, axis=1), 1, atol=1e-5)


def test_assign_outliers_and_soft_topics():
    Z = np.array([[0.0, 0], [0.1, 0], [5, 5], [5.1, 5], [0.2, 0.1], [4.9, 5.2]])
    labels = np.array([0, 0, 1, 1, -1, -1])
    new, flag = assign_outliers(Z, labels)
    assert new.tolist() == [0, 0, 1, 1, 0, 1] and flag.tolist() == [False] * 4 + [True] * 2
    P = soft_topics(Z, np.array([[0.0, 0], [5, 5]]), 1.0)
    assert np.allclose(P.sum(1), 1) and P[0, 0] > 0.99 and P[2, 1] > 0.99


def test_matched_mae_zero_for_permuted_truth_and_best_tau():
    th = np.array(make_corpus(30, seed=2)["theta"])
    assert matched_mae(th[:, [2, 0, 3, 1]], th) == pytest.approx(0, abs=1e-12)
    Z = np.random.default_rng(0).normal(size=(30, 2))
    km = KMeans(4, n_init=2, random_state=0).fit(Z)
    tau, err = best_tau(Z, km.cluster_centers_, th)
    assert tau in (0.01, 0.03, 0.1, 0.3, 1.0) and 0 <= err <= 1


# ---------------------------------------------------------------- topic representation models (Steps 9 and 10)

def _unit_rows(n, d, seed):
    g = np.random.default_rng(seed)
    x = g.normal(size=(n, d))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_mmr_with_lambda_one_equals_similarity_ranking():
    from topic_representation import keybert_rank, mmr
    w, t = _unit_rows(20, 6, 0), _unit_rows(1, 6, 1)[0]
    assert mmr(w, t, 8, lam=1.0) == keybert_rank(w, t, 8)


def test_mmr_with_lower_lambda_avoids_near_duplicates():
    from topic_representation import cosine_rows, mmr
    t = np.array([1.0, 0.0, 0.0])
    base = np.array([[1.0, 0.05, 0.0], [1.0, 0.06, 0.0], [1.0, 0.07, 0.0], [0.8, 0.6, 0.0], [0.8, 0.0, 0.6]])
    plain = mmr(base, t, 3, lam=1.0)
    diverse = mmr(base, t, 3, lam=0.4)
    def worst(idx):
        s = cosine_rows(base[idx], base[idx]); return max(s[i, j] for i in range(3) for j in range(i + 1, 3))
    assert worst(plain) > 0.99 and worst(diverse) < 0.9


def test_representative_docs_are_the_argmax_of_cosine():
    from topic_representation import cosine_rows, representative_docs
    rows = np.array([[1.0, 0.0], [0.9, 0.1], [0.1, 0.9], [0.0, 1.0], [0.5, 0.5]])
    topics = np.array([[1.0, 0.0], [0.0, 1.0]])
    labels = np.array([0, 0, 1, 1, 0])
    reps = representative_docs(rows, topics, labels, n=1)
    assert reps == [[0], [3]]
    assert reps[0][0] == int(np.argmax(cosine_rows(rows[labels == 0], topics[:1])[:, 0]))


def test_label_prompt_and_rule_labeller_count_calls():
    from topic_representation import RuleLabeller, label_prompt, synonym_pairs
    lab = RuleLabeller()
    prompt = label_prompt(["doc one", "doc two"], ["soup", "bread", "chef"])
    assert "[DOCUMENTS]" in prompt and "soup, bread, chef" in prompt
    assert lab(prompt) == "topic: food" and lab.calls == 1
    assert synonym_pairs(["cake", "pastry", "soup"]) == 1


def test_find_topics_and_centroid():
    from topic_representation import centroid, find_topics
    c = centroid(np.array([[1.0, 0.0], [0.0, 1.0]]))
    assert np.linalg.norm(c) == pytest.approx(1.0)
    best = find_topics(np.array([0.9, 0.1]), np.array([[1.0, 0.0], [0.0, 1.0]]), top=1)[0]
    assert best[0] == 0
