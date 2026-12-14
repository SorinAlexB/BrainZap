"""Word embeddings from scratch: skip-gram with negative sampling, PPMI + SVD, and GloVe (chapter 10.5).

Everything runs on a small synthetic corpus whose structure we know (gender,
royalty and age for people; country, capital and language for places), so we
can check what the embeddings have learned.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

# --------------------------------------------------------------------------- corpus

PEOPLE = {  # word: (gender, rank, age)
    "king": ("m", "royal", "adult"), "queen": ("f", "royal", "adult"),
    "prince": ("m", "royal", "child"), "princess": ("f", "royal", "child"),
    "man": ("m", "common", "adult"), "woman": ("f", "common", "adult"),
    "boy": ("m", "common", "child"), "girl": ("f", "common", "child"),
}
PLACES = [  # (country, capital, language)
    ("france", "paris", "french"), ("italy", "rome", "italian"), ("spain", "madrid", "spanish"),
    ("germany", "berlin", "german"), ("japan", "tokyo", "japanese"), ("egypt", "cairo", "egyptian"),
    ("greece", "athens", "greek"), ("russia", "moscow", "russian"),
]
_PRONOUN = {"m": ["he", "his", "him"], "f": ["she", "her", "her"]}
_RANK = {"royal": (["palace", "castle"], ["crown", "throne"]), "common": (["house", "cottage"], ["hat", "chair"])}
_AGE = {"adult": ["work", "office", "taxes"], "child": ["school", "toys", "games"]}


def _flip(value: str, options: tuple[str, str], rng: np.random.Generator, noise: float) -> str:
    """Return `value`, or with probability `noise` the other of the two options."""
    return (options[1] if value == options[0] else options[0]) if rng.random() < noise else value


def _person_sentence(rng: np.random.Generator, noise: float) -> list[str]:
    w = list(PEOPLE)[rng.integers(len(PEOPLE))]
    g, r, a = PEOPLE[w]
    g, r, a = _flip(g, ("m", "f"), rng, noise), _flip(r, ("royal", "common"), rng, noise), \
        _flip(a, ("adult", "child"), rng, noise)
    he, his, him = _PRONOUN[g]
    home, item = _RANK[r]
    templates = [
        ["the", w, "lived", "in", "a", home[rng.integers(2)]],
        ["the", w, "sat", "on", his, item[rng.integers(2)]],
        ["the", w, "went", "to", _AGE[a][rng.integers(2)]],
        [he, "said", "the", w, "loved", _AGE[a][rng.integers(3)]],
        ["everyone", "saw", "the", w, "and", "smiled", "at", him],
    ]
    return templates[rng.integers(len(templates))]


def _place_sentence(rng: np.random.Generator, noise: float) -> list[str]:
    country, capital, lang = PLACES[rng.integers(len(PLACES))]
    if rng.random() < noise:                       # the language word of some other place
        lang = PLACES[rng.integers(len(PLACES))][2]
    templates = [
        ["people", "in", country, "speak", lang],
        [country, "is", "a", "large", "country"],
        ["we", "crossed", "the", "border", "of", country],
        ["the", "streets", "of", capital, "are", "busy"],
        [capital, "is", "a", "big", "city"],
        ["we", "ate", lang, "food", "in", capital],
        ["the", lang, "flag", "flies", "over", country],
        ["the", "mayor", "of", capital, "speaks", lang],
        [capital, "is", "the", "capital", "of", country],
    ]
    return templates[rng.integers(len(templates))]


def _mixed_sentence(rng: np.random.Generator, noise: float) -> list[str]:
    w = list(PEOPLE)[rng.integers(len(PEOPLE))]
    country, capital, _ = PLACES[rng.integers(len(PLACES))]
    he = _PRONOUN[PEOPLE[w][0]][0]
    templates = [
        ["the", w, "travelled", "to", capital],
        [he, "was", "born", "in", country],
    ]
    return templates[rng.integers(len(templates))]


def make_corpus(n_sentences: int = 20000, seed: int = 0, mixed: float = 0.2, noise: float = 0.1) -> list[list[str]]:
    """Synthetic sentences: a fraction `mixed` link a person and a place, the rest split evenly.

    With probability `noise` each attribute word is drawn from the "wrong" value
    (a man in a palace, Spanish food in Paris), as real text is never perfectly regular.
    """
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_sentences):
        r = rng.random()
        gen = _mixed_sentence if r < mixed else _person_sentence if r < (1 + mixed) / 2 else _place_sentence
        out.append(gen(rng, noise))
    return out


class Vocab:
    """Words sorted by decreasing frequency (ties alphabetical), with their counts."""

    def __init__(self, sentences: list[list[str]], min_count: int = 1):
        c = Counter(w for s in sentences for w in s)
        self.words = sorted((w for w in c if c[w] >= min_count), key=lambda w: (-c[w], w))
        self.index = {w: i for i, w in enumerate(self.words)}
        self.counts = np.array([c[w] for w in self.words], dtype=np.int64)

    def __len__(self) -> int:
        return len(self.words)

    def encode(self, sentences: list[list[str]]) -> list[np.ndarray]:
        return [np.array([self.index[w] for w in s if w in self.index], dtype=np.int64) for s in sentences]


# --------------------------------------------------------------------------- skip-gram data

def noise_distribution(counts: np.ndarray, power: float = 0.75) -> np.ndarray:
    """P_n(w) proportional to count(w)^power (word2vec uses 3/4)."""
    p = counts.astype(float) ** power
    return p / p.sum()


def keep_probability(counts: np.ndarray, t: float = 1e-3) -> np.ndarray:
    """Probability of keeping each occurrence of a word under frequent-word subsampling.

    Mikolov et al. (2013b) discard an occurrence of w with probability 1 - sqrt(t / f(w)),
    where f(w) is the word's relative frequency; words with f(w) <= t are always kept.
    """
    f = counts / counts.sum()
    return np.minimum(1.0, np.sqrt(t / f))


def skipgram_pairs(encoded: list[np.ndarray], window: int = 2, rng: np.random.Generator | None = None,
                   keep: np.ndarray | None = None) -> np.ndarray:
    """All (center, context) index pairs within `window` positions, as an (n_pairs, 2) array.

    If `rng` is given, each center draws its own window size uniformly from 1..window,
    as word2vec does (nearer words are used more often), and if `keep` is also given,
    tokens are first subsampled with those keep probabilities.
    """
    out = []
    for sent in encoded:
        if keep is not None and rng is not None:
            sent = sent[rng.random(len(sent)) < keep[sent]]
        for i, w in enumerate(sent):
            b = window if rng is None else int(rng.integers(1, window + 1))
            for j in range(max(0, i - b), min(len(sent), i + b + 1)):
                if j != i:
                    out.append((w, sent[j]))
    return np.array(out, dtype=np.int64).reshape(-1, 2)


# --------------------------------------------------------------------------- SGNS

def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic function."""
    return np.where(x >= 0, 1 / (1 + np.exp(-np.abs(x))), np.exp(-np.abs(x)) / (1 + np.exp(-np.abs(x))))


def log_sigmoid(x: np.ndarray) -> np.ndarray:
    """log(sigmoid(x)) without overflow: -log(1 + exp(-x))."""
    return -np.logaddexp(0.0, -x)


def sgns_loss_and_grads(V: np.ndarray, U: np.ndarray, centers: np.ndarray, contexts: np.ndarray,
                        negatives: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Skip-gram negative-sampling loss summed over a batch, with gradients for V and U.

    For each pair (w, c) with negatives n_1..n_k:
        loss = -log sigmoid(u_c . v_w) - sum_i log sigmoid(-u_{n_i} . v_w)
    V holds the center ("input") vectors, U the context ("output") vectors.
    Returns (loss, dV, dU) where dV and dU have the shapes of V and U.
    """
    v = V[centers]                                   # (B, d)
    u_pos = U[contexts]                              # (B, d)
    u_neg = U[negatives]                             # (B, k, d)
    s_pos = np.einsum("bd,bd->b", v, u_pos)          # (B,)
    s_neg = np.einsum("bkd,bd->bk", u_neg, v)        # (B, k)
    loss = -(log_sigmoid(s_pos).sum() + log_sigmoid(-s_neg).sum())
    g_pos = sigmoid(s_pos) - 1                       # d loss / d s_pos
    g_neg = sigmoid(s_neg)                           # d loss / d s_neg
    dv = g_pos[:, None] * u_pos + np.einsum("bk,bkd->bd", g_neg, u_neg)
    dV, dU = np.zeros_like(V), np.zeros_like(U)
    np.add.at(dV, centers, dv)
    np.add.at(dU, contexts, g_pos[:, None] * v)
    np.add.at(dU, negatives.ravel(), (g_neg[:, :, None] * v[:, None, :]).reshape(-1, V.shape[1]))
    return float(loss), dV, dU


def train_sgns(encoded: list[np.ndarray], vocab_size: int, counts: np.ndarray, dim: int = 16,
               window: int = 5, k: int = 5, epochs: int = 5, batch: int = 64, lr: float = 0.1,
               t: float | None = 1e-3, seed: int = 0) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Train SGNS with minibatch SGD and a linearly decaying learning rate.

    Pairs are regenerated each epoch (random window sizes, fresh subsampling).
    The batch's gradient is the sum over its pairs, so each pair takes one SGD
    step of size `lr` as in word2vec, only applied together. `t=None` turns
    subsampling off. Returns (V, U, mean loss per pair for each epoch).
    """
    rng = np.random.default_rng(seed)
    V = (rng.random((vocab_size, dim)) - 0.5) / dim
    U = np.zeros((vocab_size, dim))
    pn = noise_distribution(counts)
    keep = None if t is None else keep_probability(counts, t)
    epoch_pairs = [skipgram_pairs(encoded, window, rng, keep) for _ in range(epochs)]
    total = sum(len(p) // batch for p in epoch_pairs)
    step, history = 0, []
    for pairs in epoch_pairs:
        pairs = pairs[rng.permutation(len(pairs))]
        losses = []
        for b in range(len(pairs) // batch):
            cen, ctx = pairs[b * batch:(b + 1) * batch].T
            neg = rng.choice(vocab_size, size=(batch, k), p=pn)
            loss, dV, dU = sgns_loss_and_grads(V, U, cen, ctx, neg)
            rate = lr * max(1e-4, 1 - step / total)
            V -= rate * dV
            U -= rate * dU
            losses.append(loss / batch)
            step += 1
        history.append(float(np.mean(losses)))
    return V, U, history


def sgns_optimum(X: np.ndarray, counts: np.ndarray, k: int = 5) -> np.ndarray:
    """The dot products u_c . v_w that minimize the expected SGNS loss (Levy and Goldberg 2014).

    X[w, c] is the expected number of (w, c) training pairs. Setting the derivative
    of X[w,c] log s(x) + k X[w,:].sum() P_n(c) log s(-x) to zero gives
    x = log(X[w, c] / (k X[w, :].sum() P_n(c))). Pairs never seen give -inf.
    """
    pn = noise_distribution(counts)
    with np.errstate(divide="ignore"):
        return np.log(X) - np.log(X.sum(axis=1, keepdims=True)) - np.log(pn)[None, :] - np.log(k)


# --------------------------------------------------------------------------- evaluation

def normalize_rows(E: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(E, axis=1, keepdims=True)
    return E / np.where(n == 0, 1, n)


def nearest(E: np.ndarray, vocab: Vocab, word: str, n: int = 3) -> list[tuple[str, float]]:
    """The n words with the highest cosine similarity to `word` (excluding itself)."""
    En = normalize_rows(E)
    sims = En @ En[vocab.index[word]]
    sims[vocab.index[word]] = -np.inf
    order = np.argsort(-sims, kind="stable")[:n]
    return [(vocab.words[i], float(sims[i])) for i in order]


def analogy(E: np.ndarray, vocab: Vocab, a: str, b: str, c: str) -> str:
    """Solve a : b :: c : ? by 3CosAdd: the word closest to b - a + c, excluding a, b, c."""
    En = normalize_rows(E)
    i = vocab.index
    target = En[i[b]] - En[i[a]] + En[i[c]]
    sims = En @ target
    for w in (a, b, c):
        sims[i[w]] = -np.inf
    return vocab.words[int(np.argmax(sims))]


def analogy_questions() -> list[tuple[str, str, str, str]]:
    """Every (a, b, c, d) with a:b :: c:d that differs in exactly one known attribute."""
    qs = []
    people = list(PEOPLE)
    for a in people:
        for b in people:
            diff = [x != y for x, y in zip(PEOPLE[a], PEOPLE[b])]
            if sum(diff) != 1:
                continue
            for c in people:
                if c in (a, b):
                    continue
                # d is c with the same attribute changed as from a to b
                want = tuple(PEOPLE[b][j] if diff[j] else PEOPLE[c][j] for j in range(3))
                if PEOPLE[c][diff.index(True)] != PEOPLE[a][diff.index(True)]:
                    continue
                d = next(w for w, attrs in PEOPLE.items() if attrs == want)
                qs.append((a, b, c, d))
    for x in PLACES:
        for y in PLACES:
            if x != y:
                qs.append((x[0], x[1], y[0], y[1]))     # country : capital
                qs.append((x[1], x[2], y[1], y[2]))     # capital : language
    return qs


def analogy_accuracy(E: np.ndarray, vocab: Vocab, questions=None) -> float:
    questions = analogy_questions() if questions is None else questions
    return float(np.mean([analogy(E, vocab, a, b, c) == d for a, b, c, d in questions]))


# --------------------------------------------------------------------------- count-based

def cooccurrence_matrix(encoded: list[np.ndarray], vocab_size: int, window: int = 5,
                        weighting: str = "count") -> np.ndarray:
    """Symmetric co-occurrence counts within `window`.

    weighting "count" adds 1 per pair, "harmonic" adds 1/distance (GloVe), and
    "dynamic" adds (window - distance + 1) / window, the expected number of times
    word2vec's random window size produces the pair.
    """
    X = np.zeros((vocab_size, vocab_size))
    for sent in encoded:
        for i, w in enumerate(sent):
            for j in range(max(0, i - window), min(len(sent), i + window + 1)):
                if j != i:
                    d = abs(i - j)
                    X[w, sent[j]] += {"count": 1.0, "harmonic": 1.0 / d,
                                      "dynamic": (window - d + 1) / window}[weighting]
    return X


def ppmi(X: np.ndarray, shift: float = 0.0) -> np.ndarray:
    """Positive pointwise mutual information max(log P(w,c) / (P(w) P(c)) - shift, 0); zero counts give 0."""
    total = X.sum()
    pw = X.sum(axis=1, keepdims=True) / total
    pc = X.sum(axis=0, keepdims=True) / total
    with np.errstate(divide="ignore"):
        pmi = np.log(X / total) - np.log(pw) - np.log(pc)
    return np.maximum(np.where(X > 0, pmi - shift, 0.0), 0.0)


def svd_embeddings(M: np.ndarray, dim: int) -> np.ndarray:
    """Rows of U_d * sqrt(S_d) from the truncated SVD of M."""
    U, S, _ = np.linalg.svd(M)
    return U[:, :dim] * np.sqrt(S[:dim])


# --------------------------------------------------------------------------- GloVe

def glove_weight(x: np.ndarray, x_max: float = 100.0, alpha: float = 0.75) -> np.ndarray:
    """GloVe's weighting f(x) = (x / x_max)^alpha for x < x_max, else 1."""
    return np.where(x < x_max, (x / x_max) ** alpha, 1.0)


def glove_loss_and_grads(W, Wt, b, bt, X, x_max: float = 100.0, alpha: float = 0.75):
    """J = sum over X_ij > 0 of f(X_ij) (w_i . w~_j + b_i + b~_j - log X_ij)^2, with its gradients."""
    i, j = np.nonzero(X)
    x = X[i, j]
    f = glove_weight(x, x_max, alpha)
    diff = np.einsum("nd,nd->n", W[i], Wt[j]) + b[i] + bt[j] - np.log(x)
    J = float((f * diff ** 2).sum())
    g = 2 * f * diff
    dW, dWt = np.zeros_like(W), np.zeros_like(Wt)
    db, dbt = np.zeros_like(b), np.zeros_like(bt)
    np.add.at(dW, i, g[:, None] * Wt[j])
    np.add.at(dWt, j, g[:, None] * W[i])
    np.add.at(db, i, g)
    np.add.at(dbt, j, g)
    return J, dW, dWt, db, dbt


def train_glove(X: np.ndarray, dim: int = 16, epochs: int = 500, lr: float = 0.2, x_max: float = 100.0,
                alpha: float = 0.75, seed: int = 0) -> tuple[np.ndarray, list[float]]:
    """Full-batch AdaGrad on the GloVe objective. Returns (W + W~, loss history)."""
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    params = [(rng.random((n, dim)) - 0.5) / dim, (rng.random((n, dim)) - 0.5) / dim, np.zeros(n), np.zeros(n)]
    hist_sq = [np.ones_like(p) for p in params]     # AdaGrad accumulators start at 1, as in the GloVe code
    history = []
    for _ in range(epochs):
        J, *grads = glove_loss_and_grads(*params, X, x_max, alpha)
        for p, g, h in zip(params, grads, hist_sq):
            h += g ** 2
            p -= lr * g / np.sqrt(h)
        history.append(J)
    return params[0] + params[1], history
