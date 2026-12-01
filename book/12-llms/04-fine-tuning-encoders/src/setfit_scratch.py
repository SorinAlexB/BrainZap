"""Few-shot classification with SetFit (chapter 12.4, Step 9).

SetFit = contrastive fine-tuning of a sentence encoder on pairs built from a few labelled
examples, then a logistic-regression head on the resulting sentence embeddings.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from torch.nn import functional as F

from encoder_finetune import Encoder, mean_pool


def all_pair_count(n: int) -> int:
    """Number of unordered pairs of n examples: n (n - 1) / 2."""
    return n * (n - 1) // 2


def sample_k_per_class(y: torch.Tensor, k: int, seed: int = 0) -> torch.Tensor:
    """Indices of k examples of every class, drawn without replacement."""
    g = torch.Generator().manual_seed(seed)
    picks = []
    for c in y.unique().tolist():
        idx = (y == c).nonzero().flatten()
        picks.append(idx[torch.randperm(len(idx), generator=g)[:k]])
    return torch.cat(picks)


def make_setfit_pairs(y: torch.Tensor, per_sample: int, seed: int = 0) -> list[tuple[int, int, float]]:
    """For every example, `per_sample` positive partners (same class) and `per_sample` negative partners
    (a different class), so the pair set is balanced. Returns (i, j, 1.0 or 0.0) triples."""
    rng = np.random.default_rng(seed)
    labels = y.tolist()
    pairs = []
    for i, c in enumerate(labels):
        same = [j for j, d in enumerate(labels) if d == c and j != i]
        other = [j for j, d in enumerate(labels) if d != c]
        for _ in range(per_sample):
            if same:
                pairs.append((i, int(rng.choice(same)), 1.0))
            pairs.append((i, int(rng.choice(other)), 0.0))
    return pairs


def cosine_regression_loss(u: torch.Tensor, v: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean squared error between cos(u, v) and the target similarity (1 for same class, 0 otherwise)."""
    return F.mse_loss(F.cosine_similarity(u, v, dim=-1), target)


def sentence_vectors(encoder: Encoder, ids: torch.Tensor) -> torch.Tensor:
    """Mean-pooled encoder output (with gradient)."""
    return mean_pool(encoder(ids), ids, encoder.pad_id)


def contrastive_finetune(pretrained: Encoder, ids: torch.Tensor, pairs: list[tuple[int, int, float]],
                         epochs: int = 1, batch: int = 16, lr: float = 1e-3, seed: int = 0) -> Encoder:
    """A fine-tuned copy of the encoder, trained so that cos(u, v) approaches the pair label."""
    enc = copy.deepcopy(pretrained)
    enc.train()
    opt = torch.optim.AdamW(enc.parameters(), lr=lr, weight_decay=0.01)
    g = torch.Generator().manual_seed(seed)
    P = torch.tensor([[a, b] for a, b, _ in pairs])
    t = torch.tensor([lab for _, _, lab in pairs])
    for _ in range(epochs):
        perm = torch.randperm(len(pairs), generator=g)
        for s in range(0, len(pairs), batch):
            b = perm[s:s + batch]
            loss = cosine_regression_loss(sentence_vectors(enc, ids[P[b, 0]]), sentence_vectors(enc, ids[P[b, 1]]), t[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return enc.eval()


@torch.no_grad()
def embed_frozen(encoder: Encoder, ids: torch.Tensor) -> np.ndarray:
    encoder.eval()
    return F.normalize(sentence_vectors(encoder, ids), dim=-1).numpy()


def fit_probe(encoder: Encoder, ids: torch.Tensor, y: torch.Tensor) -> LogisticRegression:
    """Logistic regression on frozen sentence embeddings."""
    return LogisticRegression(max_iter=1000, C=10.0).fit(embed_frozen(encoder, ids), y.numpy())


def probe_accuracy(clf: LogisticRegression, encoder: Encoder, ids: torch.Tensor, y: torch.Tensor) -> float:
    return float((clf.predict(embed_frozen(encoder, ids)) == y.numpy()).mean())


def label_name_sentences(label_words: dict[int, list[str]], n_per_label: int = 8, seed: int = 0):
    """Zero-shot SetFit training data: synthetic sentences built only from label names, like 'this text is about {label}'.
    Returns (list of word lists, labels)."""
    rng = np.random.default_rng(seed)
    sents, labels = [], []
    for c, words in label_words.items():
        for _ in range(n_per_label):
            w = rng.choice(words)
            sents.append(["the", str(w), "and", "the", str(rng.choice(words))])
            labels.append(c)
    return sents, torch.tensor(labels)


def frame_label(words: list[str]) -> int:
    """The sentence frame of the toy language: 0 adjective-first, 1 'with/near' frame, 2 'and' frame.
    It does not depend on which topic the words come from."""
    return 2 if "and" in words else (1 if ("with" in words or "near" in words) else 0)


def make_frame_task(n: int, vocab, seed: int = 0, side: str | None = "a", max_len: int = 12) -> tuple[torch.Tensor, torch.Tensor]:
    """n sentences and their frame labels, with content words restricted to one side of the synonym pairs."""
    from toy_topics import corpus
    sents, _ = corpus(n, seed=seed, side=side)
    ids = torch.tensor([vocab.encode(s, max_len) for s in sents])
    return ids, torch.tensor([frame_label(s) for s in sents])


def fewshot_compare(pretrained: Encoder, cfg, vocab, k: int, seed: int, test: tuple[torch.Tensor, torch.Tensor],
                    per_sample: int = 10, pool_size: int = 600) -> dict[str, float]:
    """Accuracy on `test` of three ways to use k labelled examples per class of the frame task:
    a linear probe on frozen embeddings, SetFit, and full fine-tuning with a new head."""
    from encoder_finetune import accuracy, clone_classifier, fit, set_trainable
    pool_x, pool_y = make_frame_task(pool_size, vocab, seed=seed)
    idx = sample_k_per_class(pool_y, k, seed)
    x, y = pool_x[idx], pool_y[idx]
    tx, ty = test
    out = {"probe": probe_accuracy(fit_probe(pretrained, x, y), pretrained, tx, ty)}
    tuned = contrastive_finetune(pretrained, x, make_setfit_pairs(y, per_sample, seed), seed=seed)
    out["setfit"] = probe_accuracy(fit_probe(tuned, x, y), tuned, tx, ty)
    model = clone_classifier(pretrained, cfg, 3, "mean", seed=seed)
    set_trainable(model, "all")
    fit(model, x, y, epochs=20, seed=seed)
    out["finetune"] = accuracy(model, tx, ty)
    return out
