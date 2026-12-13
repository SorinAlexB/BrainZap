import numpy as np
import pytest
import torch

from skipgram_glove import (PEOPLE, Vocab, analogy, analogy_accuracy, analogy_questions, cooccurrence_matrix,
                            glove_loss_and_grads, glove_weight, keep_probability, log_sigmoid, make_corpus,
                            noise_distribution, ppmi, sgns_loss_and_grads, sgns_optimum, sigmoid,
                            skipgram_pairs, svd_embeddings, train_glove, train_sgns)
from word_embeddings_solutions import (analogy_3cosmul, cbow_loss_and_grads, fit_expected_sgns,
                                       initial_sgns_loss, ppmi_smoothed)


@pytest.fixture(scope="module")
def corpus():
    sents = make_corpus(20000, seed=0)
    vocab = Vocab(sents)
    return sents, vocab, vocab.encode(sents)


def numeric_grad(f, M, h=1e-6):
    G = np.zeros_like(M)
    for idx in np.ndindex(M.shape):
        old = M[idx]
        M[idx] = old + h; up = f()
        M[idx] = old - h; down = f()
        M[idx] = old
        G[idx] = (up - down) / (2 * h)
    return G


def test_sigmoid_stable_and_correct():
    x = np.array([-800.0, -5.0, 0.0, 3.0, 800.0])
    with np.errstate(over="raise"):
        s, ls = sigmoid(x), log_sigmoid(x)
    assert np.allclose(s[1:4], 1 / (1 + np.exp(-x[1:4])))
    assert s[0] == 0.0 and s[-1] == 1.0
    assert np.isclose(ls[0], -800.0) and np.isclose(ls[2], -np.log(2))


def test_skipgram_pairs_fixed_window():
    pairs = skipgram_pairs([np.array([0, 1, 2, 3])], window=1)
    assert sorted(map(tuple, pairs)) == [(0, 1), (1, 0), (1, 2), (2, 1), (2, 3), (3, 2)]
    assert len(skipgram_pairs([np.arange(6)], window=2)) == 2 * (5 + 4)


def test_dynamic_window_matches_expected_weights():
    rng = np.random.default_rng(0)
    enc = [np.arange(12)] * 300
    pairs = skipgram_pairs(enc, window=3, rng=rng)
    dist = np.abs(pairs[:, 0] - pairs[:, 1])
    ratio = (dist == 3).sum() / (dist == 1).sum()
    # distance 1 is always used, distance 3 with probability 1/3; a 12-word sentence has 22 and 18 such pairs
    assert abs(ratio - (1 / 3) * 18 / 22) < 0.02


def test_noise_and_keep_probabilities():
    counts = np.array([1000, 100, 10, 1])
    pn = noise_distribution(counts)
    assert np.isclose(pn.sum(), 1) and np.all(np.diff(pn) < 0)
    assert pn[0] < counts[0] / counts.sum() and pn[-1] > counts[-1] / counts.sum()
    keep = keep_probability(counts, t=0.01)
    f = counts / counts.sum()
    assert np.allclose(keep, np.minimum(1, np.sqrt(0.01 / f)))


def test_sgns_gradients_match_finite_differences():
    rng = np.random.default_rng(1)
    V, U = rng.normal(size=(7, 3)), rng.normal(size=(7, 3))
    cen, ctx, neg = np.array([0, 1, 0, 4]), np.array([2, 2, 3, 0]), rng.integers(7, size=(4, 3))
    _, dV, dU = sgns_loss_and_grads(V, U, cen, ctx, neg)
    f = lambda: sgns_loss_and_grads(V, U, cen, ctx, neg)[0]
    assert np.allclose(dV, numeric_grad(f, V), atol=1e-6)
    assert np.allclose(dU, numeric_grad(f, U), atol=1e-6)


def test_sgns_loss_matches_torch_bce():
    rng = np.random.default_rng(2)
    V, U = rng.normal(size=(9, 4)), rng.normal(size=(9, 4))
    cen, ctx, neg = rng.integers(9, size=10), rng.integers(9, size=10), rng.integers(9, size=(10, 5))
    loss, _, _ = sgns_loss_and_grads(V, U, cen, ctx, neg)
    v = torch.tensor(V)[cen]
    pos = (torch.tensor(U)[ctx] * v).sum(-1)
    negs = torch.einsum("bkd,bd->bk", torch.tensor(U)[neg], v)
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    ref = bce(pos, torch.ones(10), reduction="sum") + bce(negs, torch.zeros(10, 5), reduction="sum")
    assert np.isclose(loss, ref.item())


def test_glove_gradients_match_autograd():
    rng = np.random.default_rng(3)
    X = rng.integers(0, 150, size=(6, 6)).astype(float)
    X[X < 40] = 0
    W, Wt, b, bt = rng.normal(size=(6, 2)), rng.normal(size=(6, 2)), rng.normal(size=6), rng.normal(size=6)
    J, dW, dWt, db, dbt = glove_loss_and_grads(W, Wt, b, bt, X)
    t = [torch.tensor(p, requires_grad=True) for p in (W, Wt, b, bt)]
    i, j = np.nonzero(X)
    x = torch.tensor(X[i, j])
    f = torch.where(x < 100, (x / 100) ** 0.75, torch.ones_like(x))
    Jt = (f * ((t[0][i] * t[1][j]).sum(1) + t[2][i] + t[3][j] - torch.log(x)) ** 2).sum()
    Jt.backward()
    assert np.isclose(J, Jt.item())
    for ours, p in zip((dW, dWt, db, dbt), t):
        assert np.allclose(ours, p.grad.numpy())


def test_glove_weight_values():
    assert np.allclose(glove_weight(np.array([100.0, 200.0, 50.0])), [1, 1, 0.5 ** 0.75])


def test_ppmi_and_svd():
    X = np.array([[0, 4, 1], [4, 0, 2], [1, 2, 0]], float)
    M = ppmi(X)
    total = X.sum()
    expected = np.log(4 * total / (X[0].sum() * X[:, 1].sum()))
    assert np.isclose(M[0, 1], max(expected, 0)) and M[0, 0] == 0 and np.all(M >= 0)
    E = svd_embeddings(M, 3)
    U, S, Vt = np.linalg.svd(M)
    assert np.allclose((U * S) @ Vt, M)
    assert E.shape == (3, 3) and np.allclose(np.linalg.norm(E, axis=0) ** 2, S)


def test_sgns_learns_analogies_and_matches_shifted_pmi(corpus):
    _, vocab, enc = corpus
    V, U, hist = train_sgns(enc, len(vocab), vocab.counts, dim=16, seed=0)
    assert hist[-1] < hist[0] < 5 * np.log(2) + np.log(2)
    assert analogy_accuracy(V + U, vocab) > 0.8
    assert analogy(V + U, vocab, "man", "king", "woman") == "queen"
    V2, U2, _ = train_sgns(enc[:3000], len(vocab), vocab.counts, dim=32, t=None, seed=0)
    X = cooccurrence_matrix(enc[:3000], len(vocab), weighting="dynamic")
    x_star = sgns_optimum(X, vocab.counts)
    m = X >= 20
    assert np.corrcoef((V2 @ U2.T)[m], x_star[m])[0, 1] > 0.9


def test_glove_trains_and_beats_chance(corpus):
    _, vocab, enc = corpus
    X = cooccurrence_matrix(enc, len(vocab), weighting="harmonic")
    E, hist = train_glove(X)
    assert hist[-1] < 0.01 * hist[0]
    assert analogy_accuracy(E, vocab) > 0.8


def test_analogy_questions_are_consistent():
    qs = analogy_questions()
    assert len(qs) == len(set(qs)) == 72 + 112
    for a, b, c, d in qs:
        if a in PEOPLE:
            diff_ab = [x != y for x, y in zip(PEOPLE[a], PEOPLE[b])]
            diff_cd = [x != y for x, y in zip(PEOPLE[c], PEOPLE[d])]
            assert diff_ab == diff_cd and sum(diff_ab) == 1


# ---------------------------------------------------------------- exercises

def test_ex1_initial_loss():
    rng = np.random.default_rng(0)
    V, U = rng.normal(size=(5, 3)), np.zeros((5, 3))
    loss, dV, _ = sgns_loss_and_grads(V, U, np.array([0]), np.array([1]), np.array([[2, 3, 4, 1, 0]]))
    assert np.isclose(loss, initial_sgns_loss(5)) and np.allclose(dV, 0)


def test_ex2_3cosmul(corpus):
    _, vocab, enc = corpus
    X = cooccurrence_matrix(enc, len(vocab), weighting="harmonic")
    E, _ = train_glove(X, epochs=300)
    assert analogy_3cosmul(E, vocab.words, "man", "king", "woman") == "queen"
    E2 = np.eye(4)[[0, 1, 2, 3]] + np.array([[0, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 1, 0]])
    assert analogy_3cosmul(E2, ["a", "b", "c", "d"], "a", "b", "c") == "d"


def test_ex3_cbow_gradients():
    rng = np.random.default_rng(4)
    V, U = rng.normal(size=(8, 3)), rng.normal(size=(8, 3))
    ctx, cen, neg = rng.integers(8, size=(3, 4)), np.array([1, 5, 1]), rng.integers(8, size=(3, 2))
    _, dV, dU = cbow_loss_and_grads(V, U, ctx, cen, neg)
    f = lambda: cbow_loss_and_grads(V, U, ctx, cen, neg)[0]
    assert np.allclose(dV, numeric_grad(f, V), atol=1e-6)
    assert np.allclose(dU, numeric_grad(f, U), atol=1e-6)


def test_ex4_smoothed_ppmi():
    rng = np.random.default_rng(5)
    X = rng.integers(0, 5, size=(6, 6)).astype(float)
    assert np.allclose(ppmi_smoothed(X, 1.0), ppmi(X))
    X = np.array([[10, 10, 1], [10, 10, 0], [1, 0, 0]], float)
    assert ppmi_smoothed(X, 0.75)[0, 2] < ppmi(X)[0, 2]       # rare context: lower PMI


def test_ex5_expected_loss_optimum_is_shifted_pmi():
    X = np.array([[0, 30, 10, 5], [30, 0, 20, 1], [10, 20, 0, 8], [5, 1, 8, 0]], float)
    counts = X.sum(axis=1)
    S = fit_expected_sgns(X, noise_distribution(counts), k=2)
    assert np.all(S[X == 0] < -3)                                # unseen pairs are pushed toward -inf
    x_star = sgns_optimum(X, counts, k=2)
    m = X > 0
    assert np.abs(S[m] - x_star[m]).max() < 0.05
