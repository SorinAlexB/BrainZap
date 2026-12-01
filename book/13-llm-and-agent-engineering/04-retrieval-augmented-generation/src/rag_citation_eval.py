"""Citation precision and recall, faithfulness and answer relevance for RAG answers (chapter 13.4, Step 5b).

Judges are lexical stand-ins (deterministic, free). In practice each `supports` call is an LLM or an
entailment model; the metrics around it do not change.
"""
from __future__ import annotations

import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from rag_pipeline import CITATION, IDK, SOURCE_LINE, Message, content_words, split_sentences


def statements(answer: str) -> list[tuple[str, list[int]]]:
    """Split an answer into statements (sentences) with the source numbers each one cites."""
    out = []
    # a citation written after the full stop ("... $2.40. [1]") belongs to the sentence before it
    answer = re.sub(r"([.!?])\s*((?:\[\d+\]\s*)+)", lambda m: " " + m.group(2).strip() + m.group(1) + " ", answer)
    for sent in split_sentences(answer):
        cites = [int(n) for n in CITATION.findall(sent)]
        text = CITATION.sub("", sent).strip(" .")
        if text:
            out.append((text, cites))
    return out


def supports(text: str, source_texts: list[str], threshold: float = 0.8) -> bool:
    """Lexical judge: at least `threshold` of the statement's content words appear in the sources' words."""
    words = content_words(text)
    if not words or not source_texts:
        return False
    return len(words & content_words(" ".join(source_texts))) / len(words) >= threshold


def numbered_sources(messages: list[Message]) -> dict[int, str]:
    return {int(n): t for n, t in SOURCE_LINE.findall(messages[-1]["content"])}


def citation_scores(answer: str, messages: list[Message], threshold: float = 0.8) -> dict[str, float]:
    """Citation recall and precision (Liu et al. 2023).

    recall:    share of statements supported by the union of the sources they cite (no citation: not supported)
    precision: share of citations that are relevant. A citation counts if its source supports the statement alone,
               or if the cited sources support the statement together and dropping this one breaks that.
    An abstention has no statements, and scores 1.0 for both.
    """
    if answer.strip() == IDK:
        return {"citation_recall": 1.0, "citation_precision": 1.0}
    src = numbered_sources(messages)
    stmts = statements(answer)
    supported, relevant, n_cites = 0, 0, 0
    for text, cites in stmts:
        cited = [src[n] for n in cites if n in src]
        full = supports(text, cited, threshold)
        supported += full
        for i, n in enumerate(c for c in cites if c in src):
            n_cites += 1
            alone = supports(text, [src[n]], threshold)
            others = [src[m] for m in cites if m in src and m != n]
            necessary = full and not supports(text, others, threshold)
            relevant += alone or necessary
    return {"citation_recall": supported / len(stmts) if stmts else 0.0,
            "citation_precision": relevant / n_cites if n_cites else 0.0}


def faithfulness(answer: str, messages: list[Message], threshold: float = 0.8) -> float:
    """Share of the answer's claims (statements) supported by the retrieved context as a whole, cited or not
    (the RAGAS definition). An abstention makes no claim and counts as 1.0."""
    if answer.strip() == IDK:
        return 1.0
    context = list(numbered_sources(messages).values())
    stmts = statements(answer)
    return sum(supports(t, context, threshold) for t, _ in stmts) / len(stmts) if stmts else 0.0


def fake_question_generator(answer: str, n_words: int = 5) -> list[str]:
    """Stand-in for the LLM that RAGAS asks to write the question(s) an answer would be a good answer to:
    one question per statement, built from the statement's longest content words."""
    return ["What about " + " ".join(sorted(content_words(t), key=lambda w: (-len(w), w))[:n_words]) + "?"
            for t, _ in statements(answer)]


def answer_relevance(question: str, answer: str, vectorizer: TfidfVectorizer) -> float:
    """Mean cosine between the original question and the questions regenerated from the answer (RAGAS idea).
    TF-IDF vectors are unit length, so a dot product is the cosine. An abstention is scored 0."""
    regenerated = fake_question_generator(answer)
    if answer.strip() == IDK or not regenerated:
        return 0.0
    q = vectorizer.transform([question])
    r = vectorizer.transform(regenerated)
    return float(np.mean((r @ q.T).toarray().ravel()))
