"""A retrieval-augmented generation pipeline from scratch for chapter 13.4.

load -> chunk -> index -> retrieve -> assemble prompt -> generate -> evaluate.

`FakeReader` is a deterministic STAND-IN for a chat LLM. It reads the numbered
sources in the prompt, answers with the source sentence that best matches the
question, cites it as [n], and abstains when nothing matches well. With
`guess_when_unsure=True` it imitates a model that makes something up instead.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

Message = dict[str, str]
DATA = Path(__file__).resolve().parent.parent / "data"
IDK = "I don't know based on the provided sources."

STOPWORDS = set(
    "a an the is are was were be been do does did i my me you your it its of to in on at "
    "for and or but if with from by as how what when where which who whom why can could "
    "will would should may might must much many any there this that these those than then "
    "so not no yes get got have has had after before about into up out".split()
)


# ---------------------------------------------------------------- documents and chunks

@dataclass(frozen=True)
class Doc:
    id: str
    title: str
    text: str


@dataclass(frozen=True)
class Chunk:
    id: str        # e.g. "fares#2"
    doc_id: str
    title: str
    text: str


def load_handbook(path: Path = DATA / "handbook.md") -> list[Doc]:
    """Parse '## id | Title' sections into documents."""
    docs = []
    for block in path.read_text(encoding="utf-8").split("\n## ")[1:]:
        header, _, body = block.partition("\n")
        doc_id, _, title = header.partition(" | ")
        docs.append(Doc(doc_id.strip(), title.strip(), body.strip()))
    return docs


def load_questions(path: Path = DATA / "questions.json") -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def chunk_by_words(doc: Doc, size: int, overlap: int = 0) -> list[Chunk]:
    """Fixed windows of `size` words, each starting `size - overlap` words after the last."""
    if not 0 <= overlap < size:
        raise ValueError("need 0 <= overlap < size")
    words = doc.text.split()
    step = size - overlap
    chunks = []
    for n, start in enumerate(range(0, max(len(words) - overlap, 1), step)):
        chunks.append(Chunk(f"{doc.id}#{n}", doc.id, doc.title, " ".join(words[start:start + size])))
    return chunks


def chunk_by_paragraph(doc: Doc) -> list[Chunk]:
    """One chunk per paragraph (blank-line separated)."""
    paras = [p.strip() for p in doc.text.split("\n\n") if p.strip()]
    return [Chunk(f"{doc.id}#{n}", doc.id, doc.title, p) for n, p in enumerate(paras)]


# ---------------------------------------------------------------- retrieval

class TfidfRetriever:
    """Rank chunks by cosine similarity of TF-IDF vectors (chapter 13.3).

    With `with_title=True` each chunk is indexed as 'title. text', so a chunk
    that never repeats its topic's name can still be found by it.
    """

    def __init__(self, chunks: list[Chunk], with_title: bool = True):
        self.chunks = chunks
        texts = [f"{c.title}. {c.text}" if with_title else c.text for c in chunks]
        self.vectorizer = TfidfVectorizer(sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(texts)

    def retrieve(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        scores = (self.matrix @ self.vectorizer.transform([query]).T).toarray().ravel()
        order = np.argsort(-scores, kind="stable")[:k]
        return [(self.chunks[i], float(scores[i])) for i in order]


# ---------------------------------------------------------------- prompt assembly

SYSTEM = (
    "You answer questions about Port Aldin Transit using only the numbered sources. "
    "Cite the source of every claim as [n]. If the sources do not contain the answer, "
    f"reply exactly: {IDK}"
)


def build_messages(question: str, hits: list[tuple[Chunk, float]],
                   max_context_words: int = 400) -> list[Message]:
    """System rules + a user turn with numbered sources and the question.

    Sources are added in rank order until the word budget is used up.
    """
    lines, used = [], 0
    for chunk, _ in hits:
        n_words = len(chunk.text.split())
        if used + n_words > max_context_words:
            break
        lines.append(f"[{len(lines) + 1}] ({chunk.title}) {chunk.text}")
        used += n_words
    sources = "\n".join(lines) if lines else "(no sources)"
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Sources:\n{sources}\n\nQuestion: {question}"}]


# ---------------------------------------------------------------- the fake reader

def content_words(text: str) -> set[str]:
    """Lowercased words minus stopwords, with a crude plural strip ('dogs' -> 'dog', 'buses' -> 'bus')."""
    out = set()
    for w in re.findall(r"[a-z0-9$%:.\-]+", text.lower()):
        w = w.strip(".:-")
        if not w or w in STOPWORDS:
            continue
        if len(w) > 4 and w.endswith("ses"):
            w = w[:-2]
        elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.add(w)
    return out


def split_sentences(text: str) -> list[str]:
    """Split on '.', '!' or '?' followed by a space and a capital letter."""
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", text) if s.strip()]


SOURCE_LINE = re.compile(r"^\[(\d+)\] (?:\([^)]*\) )?(.*)$", re.M)


@dataclass
class FakeReader:
    """Deterministic stand-in for a chat LLM answering from sources.

    It answers with the best-matching source sentence when it shares at least
    `min_overlap` content words with the question, else abstains (or guesses).
    """

    min_overlap: int = 2
    guess_when_unsure: bool = False
    calls: int = 0

    def __call__(self, messages: list[Message]) -> str:
        self.calls += 1
        user = messages[-1]["content"]
        question = user.rsplit("Question:", 1)[-1].strip()
        q_words = content_words(question)
        best, best_score = None, 0
        for n, text in SOURCE_LINE.findall(user):
            for sent in split_sentences(text):
                score = len(q_words & content_words(sent))
                if score > best_score:
                    best, best_score = (int(n), sent), score
        if best is not None and best_score >= self.min_overlap:
            return f"{best[1]} [{best[0]}]"
        if self.guess_when_unsure:
            return "Yes, that costs $3.00 on all services [1]."   # fluent and unsupported
        return IDK


# ---------------------------------------------------------------- evaluation

def normalize(text: str) -> str:
    return " ".join(text.lower().split())


def is_relevant(chunk: Chunk, item: dict) -> bool:
    """A chunk is relevant if it contains the gold answer phrase."""
    return item["answer"] is not None and normalize(item["answer"]) in normalize(chunk.text)


def retrieval_metrics(retriever: TfidfRetriever, items: list[dict], ks=(1, 3, 5)) -> dict:
    """recall@k, hit@k and MRR over the answerable questions.

    For one question with relevant set R and top-k list T:
      recall@k = |R ∩ T| / |R|          (share of the relevant chunks found)
      hit@k    = 1 if R ∩ T is non-empty (at least one relevant chunk found)
      RR       = 1 / rank of the first relevant chunk (0 if there is none)
    Each is averaged over questions; the mean of RR is MRR.
    """
    answerable = [it for it in items if it["answer"] is not None]
    n_all = len(retriever.chunks)
    recall = {k: 0.0 for k in ks}
    hit = {k: 0 for k in ks}
    rr = []
    for it in answerable:
        ranked = [c for c, _ in retriever.retrieve(it["q"], n_all)]
        flags = [is_relevant(c, it) for c in ranked]
        n_rel = sum(flags)
        first = flags.index(True) + 1 if n_rel else None
        rr.append(1 / first if first else 0.0)
        for k in ks:
            found = sum(flags[:k])
            recall[k] += found / n_rel if n_rel else 0.0
            hit[k] += found > 0
    n = len(answerable)
    out = {f"recall@{k}": recall[k] / n for k in ks}
    out.update({f"hit@{k}": hit[k] / n for k in ks})
    out["mrr"] = sum(rr) / n
    return out


CITATION = re.compile(r"\[(\d+)\]")


def cited_sources(answer: str, messages: list[Message]) -> list[str]:
    """Texts of the sources an answer cites (unknown numbers are skipped)."""
    sources = dict(SOURCE_LINE.findall(messages[-1]["content"]))
    return [sources[n] for n in CITATION.findall(answer) if n in sources]


def is_faithful(answer: str, messages: list[Message], threshold: float = 0.8) -> bool:
    """Every claim must be backed by what it cites.

    Lexical check: with the citations removed, at least `threshold` of the
    answer's content words must appear in the cited sources. An answer with no
    valid citation is unfaithful. Abstaining is trivially faithful.
    """
    if answer.strip() == IDK:
        return True
    cited = cited_sources(answer, messages)
    if not cited:
        return False
    words = content_words(CITATION.sub("", answer))
    support = content_words(" ".join(cited))
    return bool(words) and len(words & support) / len(words) >= threshold


def answer_metrics(reader, retriever, items: list[dict], k: int = 3,
                   max_context_words: int = 400) -> dict:
    """Run the full pipeline on every question and score the answers.

    correct: answerable and the gold phrase appears in the answer.
    abstain_ok: unanswerable and the reader abstained.
    faithful: the answer passes the lexical support check.
    """
    rows = []
    for it in items:
        hits = retriever.retrieve(it["q"], k) if retriever is not None and k > 0 else []
        messages = build_messages(it["q"], hits, max_context_words)
        answer = reader(messages)
        rows.append({
            "q": it["q"], "answer": answer,
            "correct": it["answer"] is not None and normalize(it["answer"]) in normalize(answer),
            "abstain_ok": it["answer"] is None and answer == IDK,
            "faithful": is_faithful(answer, messages),
            "context_words": sum(len(c.text.split()) for c, _ in hits),
        })
    answerable = [r for r, it in zip(rows, items) if it["answer"] is not None]
    unanswerable = [r for r, it in zip(rows, items) if it["answer"] is None]
    return {
        "accuracy": sum(r["correct"] for r in answerable) / len(answerable),
        "abstain_rate_unanswerable": sum(r["abstain_ok"] for r in unanswerable) / max(len(unanswerable), 1),
        "faithfulness": sum(r["faithful"] for r in rows) / len(rows),
        "mean_context_words": sum(r["context_words"] for r in rows) / len(rows),
        "rows": rows,
    }
