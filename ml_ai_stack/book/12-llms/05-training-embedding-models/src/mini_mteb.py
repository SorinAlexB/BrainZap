"""A miniature multi-task embedding benchmark in the spirit of MTEB (chapter 12.5, Step 9).

Four task families, each scored so that higher is better: retrieval (recall@10), semantic textual similarity
(Spearman), clustering (adjusted Rand index of k-means against the topic) and classification (accuracy of a
logistic-regression probe on frozen embeddings, predicting the concept of the sentence subject).
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score

from contrastive_embed import canonical, recall_at_k
from sbert_objectives import NOUNS, concepts, encode_words, sts_scores
from toy_topics import SIDE, SYNONYM

TASKS = ("retrieval", "sts", "clustering", "classification")


def subject_concept(words: list[str]) -> str:
    """The side-a concept of the first noun of a sentence (the subject)."""
    w = next(x for x in words if x in NOUNS)
    return w if SIDE[w] == "a" else SYNONYM[w]


def _embed(embed_fn, ids: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return embed_fn(ids)


def run_mini_mteb(embed_fn, vocab, pairs, sts, sents, topics, seed: int = 0) -> dict[str, float]:
    """Score one embedding function on all four tasks.

    pairs : list of (sentence, paraphrase, topic) for retrieval (gallery = all paraphrases);
    sts   : (words a, words b, gold) as returned by make_sts;
    sents, topics : sentences and topic ids for clustering and classification.
    """
    qa = torch.nn.functional.normalize(_embed(embed_fn, encode_words([p[0] for p in pairs], vocab)), dim=-1)
    qb = torch.nn.functional.normalize(_embed(embed_fn, encode_words([p[1] for p in pairs], vocab)), dim=-1)
    out = {"retrieval": float(recall_at_k(qa, qb, ks=(10,))[10])}
    A, B, gold = sts
    out["sts"] = sts_scores(embed_fn, encode_words(A, vocab), encode_words(B, vocab), gold)["spearman"]
    X = torch.nn.functional.normalize(_embed(embed_fn, encode_words(sents, vocab)), dim=-1).numpy()
    km = KMeans(n_clusters=len(set(topics)), n_init=5, random_state=seed).fit(X)
    out["clustering"] = float(adjusted_rand_score(topics, km.labels_))
    y = np.array([subject_concept(s) for s in sents])
    half = len(sents) // 2
    probe = LogisticRegression(max_iter=2000).fit(X[:half], y[:half])
    out["classification"] = float(probe.score(X[half:], y[half:]))
    return out


def rank_by_task(scores: dict[str, dict[str, float]]) -> dict[str, list[str]]:
    """For each task, the model names from best to worst."""
    return {t: sorted(scores, key=lambda m: -scores[m][t]) for t in TASKS}
