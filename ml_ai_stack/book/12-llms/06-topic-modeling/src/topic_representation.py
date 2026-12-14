"""Topic representation models for chapter 12.6 (Steps 9 and 10): KeyBERT-style reranking, maximal marginal
relevance, representative documents, a prompt-based labeller and topic search."""
from __future__ import annotations

import numpy as np

from toy_topics import SYNONYM
from topic_pipeline import WORD_TOPIC


def doc_ctfidf(X, class_weights: np.ndarray, class_counts_: np.ndarray) -> np.ndarray:
    """Documents scored on the c-TF-IDF scale: each document's count row times the same idf multiplier that
    `ctfidf` applied to the classes, so a document row and a topic row are comparable. Shape (D, V)."""
    counts = class_counts_.astype(float)
    mult = np.log1p(counts.sum(1).mean() / np.maximum(counts.sum(0), 1e-12))
    Xd = X.toarray() if hasattr(X, "toarray") else np.asarray(X, dtype=float)
    return Xd * mult


def cosine_rows(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    P = P / np.maximum(np.linalg.norm(P, axis=1, keepdims=True), 1e-12)
    Q = Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-12)
    return P @ Q.T


def representative_docs(doc_rows: np.ndarray, topic_rows: np.ndarray, labels: np.ndarray, n: int = 4) -> list[list[int]]:
    """For each topic, the n documents of that topic whose c-TF-IDF row has the highest cosine with the topic's row."""
    sims = cosine_rows(doc_rows, topic_rows)                       # (D, K)
    out = []
    for k in range(len(topic_rows)):
        idx = np.flatnonzero(np.asarray(labels) == k)
        out.append(idx[np.argsort(-sims[idx, k])[:n]].tolist())
    return out


def centroid(embeddings: np.ndarray) -> np.ndarray:
    """Unit-length mean of unit vectors."""
    c = embeddings.mean(0)
    return c / np.linalg.norm(c)


def keybert_rank(word_emb: np.ndarray, topic_emb: np.ndarray, n: int) -> list[int]:
    """Indices of the n candidate words with the highest cosine to the topic embedding."""
    sims = cosine_rows(word_emb, topic_emb[None])[:, 0]
    return np.argsort(-sims, kind="stable")[:n].tolist()


def mmr(word_emb: np.ndarray, topic_emb: np.ndarray, n: int, lam: float = 0.5) -> list[int]:
    """Maximal marginal relevance (Carbonell and Goldstein 1998). Greedily choose, n times, the candidate w maximising
        lam * sim(w, topic) - (1 - lam) * max over already chosen s of sim(w, s).
    lam = 1 is plain similarity ranking; smaller lam penalises words close to the ones already chosen."""
    rel = cosine_rows(word_emb, topic_emb[None])[:, 0]
    pair = cosine_rows(word_emb, word_emb)
    chosen: list[int] = []
    while len(chosen) < min(n, len(rel)):
        best, best_score = -1, -np.inf
        for w in range(len(rel)):
            if w in chosen:
                continue
            red = max((pair[w, s] for s in chosen), default=0.0)
            score = lam * rel[w] - (1 - lam) * red
            if score > best_score:
                best, best_score = w, score
        chosen.append(best)
    return chosen


def label_prompt(documents: list[str], keywords: list[str], max_chars: int = 140) -> str:
    """The BERTopic-style labelling prompt with [DOCUMENTS] and [KEYWORDS] filled in."""
    docs = "\n".join(f"- {d[:max_chars]}" for d in documents)
    return ("I have a topic that contains the following documents:\n[DOCUMENTS]\n" + docs +
            "\nThe topic is described by the following keywords: [KEYWORDS]\n" + ", ".join(keywords) +
            "\nBased on the information above, extract a short topic label in the following format:\ntopic: <label>")


class RuleLabeller:
    """A deterministic stand-in for an LLM. It reads the keywords in the prompt and answers with the name of the toy
    topic that most of them belong to. It counts its calls, which is the quantity that costs money in practice."""

    def __init__(self):
        self.calls = 0

    def __call__(self, prompt: str) -> str:
        self.calls += 1
        kw = prompt.split("[KEYWORDS]\n")[1].split("\n")[0].split(", ")
        votes = [WORD_TOPIC[w] for w in kw if w in WORD_TOPIC]
        return "topic: " + (max(set(votes), key=votes.count) if votes else "unknown")


def find_topics(term_emb: np.ndarray, topic_embs: np.ndarray, top: int = 2) -> list[tuple[int, float]]:
    """Topics most similar to a search term: cosine between the term's embedding and each topic embedding."""
    sims = cosine_rows(term_emb[None], topic_embs)[0]
    order = np.argsort(-sims)[:top]
    return [(int(k), float(sims[k])) for k in order]


def synonym_pairs(words: list[str]) -> int:
    """Number of pairs in the list that are synonyms of each other: a count of redundant keywords."""
    return sum(1 for i, a in enumerate(words) for b in words[i + 1:] if SYNONYM.get(a) == b)
