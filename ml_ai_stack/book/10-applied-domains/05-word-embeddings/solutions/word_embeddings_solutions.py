"""Reference solutions for the chapter 10.5 exercises.

Exercise 1 (by hand). With U = 0 every score s is 0 and sigma(0) = 1/2, so each of
the k + 1 terms of the loss is -log(1/2) = log 2: the loss is (k + 1) log 2,
4.159 for k = 5. The gradient for v_w is (sigma(s) - 1) u_c + sum_i sigma(s_i) u_{n_i} = 0,
because every u is 0. The gradients for the u's are (sigma(0) - 1) v_w = -v_w / 2 for the
real context and v_w / 2 for each negative, so the first step moves only U, and V starts
moving one step later. That is why word2vec can initialize U at exactly zero but not V:
if V were zero too, every gradient would be zero forever.

Exercise 2 (3CosMul). On the chapter's 184 analogy questions, 3CosMul and 3CosAdd
both reach 0.940 on the GloVe vectors; on the PPMI + SVD vectors 3CosMul gets
0.696 against 0.707 for 3CosAdd. On this small corpus the two rules are
equivalent within noise.

Exercise 4 (smoothed context distribution). PPMI + SVD (dim 16) scores 0.707 on
the analogies with cds = 1 (plain PPMI) and 0.582 with cds = 0.75. Here the
smoothing hurts: the benefit reported by Levy, Goldberg and Dagan (2015) comes
from real corpora with many rare context words, and this artificial corpus has
few.

Exercise 5 (why small d falls short). V Uᵀ has rank at most d, so it can only
approximate the n x n matrix x*. The loss weights each entry by
X_wc + k X_w P_n(c), so the frequent pairs are fitted best, as the frequent-pair
correlation of Step 5 shows; rare pairs are sacrificed.
"""
from __future__ import annotations

import numpy as np

from skipgram_glove import log_sigmoid, normalize_rows, sigmoid


def initial_sgns_loss(k: int) -> float:
    """Exercise 1: the SGNS loss of one pair when all scores are 0."""
    return (k + 1) * float(np.log(2.0))


def analogy_3cosmul(E: np.ndarray, words: list[str], a: str, b: str, c: str, eps: float = 1e-3) -> str:
    """Exercise 2: 3CosMul (Levy and Goldberg 2014b) for a : b :: c : ?.

    argmax_d cos'(d, b) cos'(d, c) / (cos'(d, a) + eps), with cos' = (cos + 1) / 2 in [0, 1],
    excluding a, b and c.
    """
    En = normalize_rows(E)
    idx = {w: i for i, w in enumerate(words)}
    cos = lambda w: (En @ En[idx[w]] + 1) / 2
    score = cos(b) * cos(c) / (cos(a) + eps)
    for w in (a, b, c):
        score[idx[w]] = -np.inf
    return words[int(np.argmax(score))]


def cbow_loss_and_grads(V: np.ndarray, U: np.ndarray, contexts: np.ndarray, centers: np.ndarray,
                        negatives: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Exercise 3: CBOW with negative sampling.

    contexts: (B, m) context word ids; centers: (B,); negatives: (B, k).
    h = mean of the m context vectors V[contexts]; loss per example
    -log sigma(u_center . h) - sum_i log sigma(-u_{n_i} . h).
    """
    m = contexts.shape[1]
    h = V[contexts].mean(axis=1)                         # (B, d)
    u_pos, u_neg = U[centers], U[negatives]
    s_pos = np.einsum("bd,bd->b", h, u_pos)
    s_neg = np.einsum("bkd,bd->bk", u_neg, h)
    loss = -(log_sigmoid(s_pos).sum() + log_sigmoid(-s_neg).sum())
    g_pos, g_neg = sigmoid(s_pos) - 1, sigmoid(s_neg)
    dh = g_pos[:, None] * u_pos + np.einsum("bk,bkd->bd", g_neg, u_neg)
    dV, dU = np.zeros_like(V), np.zeros_like(U)
    np.add.at(dV, contexts.ravel(), np.repeat(dh / m, m, axis=0))   # each context vector gets dh / m
    np.add.at(dU, centers, g_pos[:, None] * h)
    np.add.at(dU, negatives.ravel(), (g_neg[:, :, None] * h[:, None, :]).reshape(-1, V.shape[1]))
    return float(loss), dV, dU


def ppmi_smoothed(X: np.ndarray, cds: float = 0.75) -> np.ndarray:
    """Exercise 4: PPMI with context distribution smoothing (Levy, Goldberg and Dagan 2015).

    P(c) is replaced by count(c)^cds / sum count^cds; cds = 1 gives plain PPMI.
    Raising P(c) for rare contexts lowers their inflated PMI.
    """
    total = X.sum()
    pw = X.sum(axis=1, keepdims=True) / total
    cc = X.sum(axis=0, keepdims=True) ** cds
    pc = cc / cc.sum()
    with np.errstate(divide="ignore"):
        pmi = np.log(X / total) - np.log(pw) - np.log(pc)
    return np.maximum(np.where(X > 0, pmi, 0.0), 0.0)


def fit_expected_sgns(X: np.ndarray, pn: np.ndarray, k: int = 5, steps: int = 2000, lr: float = 1.0) -> np.ndarray:
    """Exercise 5: minimize the *expected* SGNS loss over a free score matrix S (any rank).

    L(S) = - sum_{w,c} [ X_wc log s(S_wc) + k X_w P_n(c) log s(-S_wc) ], with X_w = X[w, :].sum().
    Each entry is its own one-variable problem, so gradient descent on S, with each
    entry's step divided by its weight X_wc + k X_w P_n(c), converges to
    x* = log(X_wc / (k X_w P_n(c))) where X_wc > 0, and drifts to -inf where X_wc = 0.
    """
    pos = X
    neg = k * X.sum(axis=1, keepdims=True) * pn[None, :]
    S = np.zeros_like(X, dtype=float)
    for _ in range(steps):
        G = -pos * (1 - sigmoid(S)) + neg * sigmoid(S)       # dL/dS
        S -= lr * G / (pos + neg)
    return S
