"""One model, several representations (chapter 10.7, Step 11): "will this question get an answer?" with a bag of
words, an embedding bag, text-derived tabular features, a numeric field raw and bucketed, an ablation table, a planted
spurious token found by permutation importance, and a word-order (negation) example."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

VOCAB = 120          # token ids 0..119
SPURIOUS = 119       # an annotation token that tracks the label in training data only
ENDQ = 118           # the question mark that ends some questions
N_BUCKETS = 8


def make_reviews(n: int, seed: int, leak: float = 0.9):
    """Synthetic questions: (token lists, asker reputation, number of tags, label 'gets an answer').

    Tokens 0-9 lean toward answered questions and 10-19 toward unanswered ones; the rest is noise. A question mark
    ends 70% of answered and 40% of unanswered questions, and answered ones carry more tags. Reputation matters in
    a non-monotone way (best in the middle). The annotation token SPURIOUS appears with probability `leak` when the
    label is 1 and `1 - leak` when it is 0; set leak=0.5 for a clean test set."""
    rng = np.random.default_rng(seed)
    price = np.exp(rng.normal(3.0, 0.7, n))
    mid = np.exp(-((np.log(price) - 3.0) ** 2) / (2 * 0.3 ** 2))
    p = 1.0 / (1.0 + np.exp(-(3.0 * mid - 1.6)))
    y = (rng.random(n) < p).astype(int)
    tags = rng.poisson(1.0 + y).astype(float)
    lists = []
    for i in range(n):
        k = int(rng.integers(6, 16))
        toks = list(rng.integers(20, ENDQ, k))
        lean = 0.2 + 0.6 * y[i]                          # P(an informative token is the answered-leaning kind)
        for _ in range(int(rng.integers(0, 4))):
            toks.append(int(rng.integers(0, 10)) if rng.random() < lean else int(rng.integers(10, 20)))
        if rng.random() < (leak if y[i] else 1.0 - leak):
            toks.append(SPURIOUS)
        rng.shuffle(toks)
        if rng.random() < (0.7 if y[i] else 0.4):
            toks.append(ENDQ)
        lists.append([int(t) for t in toks])
    return lists, price, tags, y


def text_stats(lists, tags) -> np.ndarray:
    """Hand-built tabular features of a question: length, distinct words, ends with a question mark, number of tags."""
    return np.array([[len(t), len(set(t)), float(t[-1] == ENDQ) if t else 0.0, g] for t, g in zip(lists, tags)])


def bucket_edges(price, n_buckets: int = N_BUCKETS) -> np.ndarray:
    """Quantile edges learned on training prices."""
    return np.quantile(price, np.linspace(0, 1, n_buckets + 1)[1:-1])


class ReviewNet(nn.Module):
    """One network, four optional views of the same row. A view that is switched off contributes nothing."""

    def __init__(self, use=("bow", "stats", "price"), dim: int = 8, n_buckets: int = N_BUCKETS):
        super().__init__()
        self.use = tuple(use)
        self.bow = nn.EmbeddingBag(VOCAB, dim, mode="mean") if "bag" in use else None
        self.lin = nn.Linear(VOCAB, 1) if "bow" in use else None
        self.stats = nn.Linear(4, 1) if "stats" in use else None
        self.bucket = nn.Embedding(n_buckets, 1) if "price" in use else None
        self.num = nn.Linear(1, 1) if "price_num" in use else None
        self.bag_head = nn.Linear(dim, 1) if "bag" in use else None

    def forward(self, multi_hot, tokens, offsets, stats, buckets, price_z):
        out = torch.zeros(multi_hot.shape[0], 1)
        if self.lin is not None:
            out = out + self.lin(multi_hot)
        if self.bow is not None:
            out = out + self.bag_head(self.bow(tokens, offsets))
        if self.stats is not None:
            out = out + self.stats(stats)
        if self.bucket is not None:
            out = out + self.bucket(buckets)
        if self.num is not None:
            out = out + self.num(price_z)
        return out.squeeze(-1)


def encode(lists, price, tags, edges, stat_mu, stat_sd, price_mu, price_sd):
    """Turn raw rows into the tensors ReviewNet expects, using statistics learned on the training rows."""
    mh = np.zeros((len(lists), VOCAB), dtype=np.float32)
    for i, t in enumerate(lists):
        mh[i, list(set(t))] = 1.0
    tokens = torch.tensor([x for t in lists for x in t], dtype=torch.long)
    offsets = torch.tensor(np.cumsum([0] + [len(t) for t in lists[:-1]]), dtype=torch.long)
    stats = torch.tensor((text_stats(lists, tags) - stat_mu) / stat_sd, dtype=torch.float32)
    buckets = torch.tensor(np.searchsorted(edges, price), dtype=torch.long)
    price_z = torch.tensor(((np.log(price) - price_mu) / price_sd)[:, None], dtype=torch.float32)
    return torch.tensor(mh), tokens, offsets, stats, buckets, price_z


def fit_review_model(train, use, epochs: int = 300, seed: int = 0, lr: float = 0.05, l2: float = 1e-3):
    """Fit on (lists, price, tags, y). Returns (net, encoder) where encoder(lists, price, tags) gives model inputs."""
    lists, price, tags, y = train
    st = text_stats(lists, tags)
    stat_mu, stat_sd = st.mean(0), st.std(0)
    lp = np.log(price)
    price_mu, price_sd = lp.mean(), lp.std()
    edges = bucket_edges(price)
    enc = lambda l, p, g: encode(l, p, g, edges, stat_mu, stat_sd, price_mu, price_sd)
    torch.manual_seed(seed)
    net = ReviewNet(use)
    opt = torch.optim.Adam(net.parameters(), lr, weight_decay=l2)
    X, Y = enc(lists, price, tags), torch.tensor(y, dtype=torch.float32)
    for _ in range(epochs):
        opt.zero_grad()
        nn.functional.binary_cross_entropy_with_logits(net(*X), Y).backward()
        opt.step()
    return net, enc


def accuracy(net, enc, data) -> float:
    lists, price, tags, y = data
    with torch.no_grad():
        pred = (net(*enc(lists, price, tags)) > 0).numpy().astype(int)
    return float((pred == y).mean())


def permute_token(lists, token: int, seed: int = 0):
    """Shuffle which rows contain `token`, keeping how many do: the token's relationship to everything else breaks."""
    rng = np.random.default_rng(seed)
    has = np.array([token in t for t in lists])
    has = rng.permutation(has)
    out = []
    for t, h in zip(lists, has):
        base = [x for x in t if x != token]
        out.append(base + [token] if h else base)
    return out


def token_importance(net, enc, data, tokens, seed: int = 0) -> dict[int, float]:
    """Accuracy lost when one token's presence is shuffled across the rows of `data`."""
    lists, price, tags, y = data
    base = accuracy(net, enc, data)
    return {t: base - accuracy(net, enc, (permute_token(lists, t, seed), price, tags, y)) for t in tokens}


# ------------------------------------------------------------ word order: "not good"
GOOD, BAD, NOT = 0, 1, 2
NEG_VOCAB = 40


def make_negation_task(n: int, seed: int):
    """Sentences of filler tokens (3..39) with exactly one sentiment word, GOOD or BAD, that is immediately preceded
    by NOT in 40% of them. The label is 1 for "good" and "not bad", 0 for "bad" and "not good"."""
    rng = np.random.default_rng(seed)
    rows, y = [], np.empty(n, dtype=int)
    for i in range(n):
        senti, negated = int(rng.integers(0, 2)), bool(rng.random() < 0.4)
        left = list(rng.integers(3, NEG_VOCAB, int(rng.integers(0, 5))))
        right = list(rng.integers(3, NEG_VOCAB, int(rng.integers(0, 5))))
        rows.append([int(t) for t in left] + ([NOT] if negated else []) + [senti] + [int(t) for t in right])
        y[i] = int(senti == GOOD) ^ int(negated)
    return rows, y


def unigram_features(rows) -> np.ndarray:
    X = np.zeros((len(rows), NEG_VOCAB))
    for i, r in enumerate(rows):
        X[i, list(set(r))] = 1.0
    return X


def bigram_features(rows) -> np.ndarray:
    """Unigram columns followed by one column per ordered pair (a, b) of adjacent tokens among the sentiment words."""
    pairs = [(NOT, GOOD), (NOT, BAD)]
    extra = np.zeros((len(rows), len(pairs)))
    for i, r in enumerate(rows):
        adj = set(zip(r[:-1], r[1:]))
        for j, p in enumerate(pairs):
            extra[i, j] = float(p in adj)
    return np.c_[unigram_features(rows), extra]
