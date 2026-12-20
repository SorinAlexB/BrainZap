"""Question answering from scratch: a synthetic biography corpus, SQuAD-style exact match and F1, an
extractive reader that predicts answer start and end positions, span decoding with a length limit,
unanswerable questions with a no-answer threshold (SQuAD 2.0), BM25 retrieval over many passages, and an
open-domain retriever-reader pipeline whose errors are split between the two stages. Chapter 10.16."""
from __future__ import annotations

import math
import random
import re
import string
from collections import Counter

import numpy as np
import torch
from torch import nn

FIRST = ["anna", "bob", "carla", "dmitri", "elena", "farid", "greta", "hugo", "ines", "jonas", "kemal", "lena",
         "marco", "nadia", "oscar", "petra", "quinn", "rosa", "samir", "tara", "umar", "vera", "wim", "yara",
         "aiko", "bram", "chloe", "dario", "esra", "femi", "gil", "hana", "ivo", "jana", "kofi", "lior", "mila",
         "noor", "otto", "pia"]
LAST = ["berg", "costa", "duval", "eriksen", "fischer", "garcia", "haddad", "ivanova", "jensen", "kowalski",
        "lindqvist", "moreau", "novak", "okafor", "perez", "rossi", "silva", "tanaka", "urban", "weber",
        "abara", "brandt", "celik", "dimitrov", "evans", "falk", "gruber", "horvat", "ito", "juarez"]
CITIES = ["lisbon", "oslo", "lyon", "porto", "krakow", "leeds", "graz", "turin", "malmo", "ghent", "bilbao",
          "brno", "cork", "basel", "split", "tartu", "pecs", "aarhus", "bergen", "bonn"]
JOBS = ["pilot", "baker", "nurse", "architect", "chemist", "farmer", "judge", "sculptor", "teacher", "plumber",
        "librarian", "surgeon", "violinist", "geologist", "translator"]
FOODS = ["soup", "pasta", "rice", "dumplings", "salad", "curry", "bread", "cheese", "fish", "olives"]
INSTR = ["guitar", "piano", "cello", "drums", "flute", "violin", "trumpet", "harp"]

# relation -> (sentence templates with {x}, question templates)
RELATIONS = {
    "born": (["{p} was born in {x} in {y} .", "born in {x} , {p} grew up near the sea ."],
             ["where was {p} born ?", "in which city was {p} born ?"]),
    "year": (["{p} was born in {c} in {x} .", "in {x} , {p} was born ."],
             ["when was {p} born ?", "in what year was {p} born ?"]),
    "job": (["{p} works as a {x} .", "for many years {p} has been a {x} ."],
            ["what does {p} do for a living ?", "what is the job of {p} ?"]),
    "food": (["the favourite food of {p} is {x} .", "{p} likes {x} more than anything ."],
             ["what food does {p} like most ?", "what is the favourite food of {p} ?"]),
    "instrument": (["{p} plays the {x} every evening .", "on weekends {p} plays the {x} ."],
                   ["which instrument does {p} play ?", "what does {p} play on weekends ?"]),
}
VALUES = {"born": CITIES, "job": JOBS, "food": FOODS, "instrument": INSTR}


def tokenize(text: str) -> list[str]:
    return text.lower().split()


def make_people(n: int, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    if n > len(FIRST) * len(LAST):
        raise ValueError("not enough distinct names")
    people, seen = [], set()
    while len(people) < n:
        name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
        if name in seen:
            continue
        seen.add(name)
        people.append({"name": name, "born": rng.choice(CITIES), "year": str(rng.randint(1940, 2005)),
                       "job": rng.choice(JOBS), "food": rng.choice(FOODS), "instrument": rng.choice(INSTR)})
    return people


def passage_for(person: dict, rng: random.Random, drop: str | None = None, distractor: dict | None = None):
    """A short biography with the facts in random order. `drop` leaves one relation out (its questions become
    unanswerable); `distractor` adds a sentence about another person, so the reader must check the name."""
    sents = []
    for r in rng.sample(["birth", "job", "food", "instrument"], 4):
        if r == "birth":
            p, c, y = person["name"], person["born"], person["year"]
            if drop == "born":                  # keep the year, leave out the city
                sents.append(f"in {y} , {p} was born .")
            elif drop == "year":                # keep the city, leave out the year
                sents.append(f"born in {c} , {p} grew up near the sea .")
            elif rng.random() < 0.5:
                sents.append(f"{p} was born in {c} in {y} .")
            else:
                sents.append(f"born in {c} , {p} grew up near the sea .")
                sents.append(f"in {y} , {p} was born .")
        elif r != drop:
            sents.append(rng.choice(RELATIONS[r][0]).format(p=person["name"], x=person[r]))
    if distractor is not None:
        r = rng.choice(["job", "food", "instrument"])
        sents.insert(rng.randrange(len(sents) + 1),
                     rng.choice(RELATIONS[r][0]).format(p=distractor["name"], x=distractor[r], y="", c=""))
    return " ".join(sents)


def find_span(tokens: list[str], answer: list[str], name: list[str] | None = None):
    """First occurrence of the answer tokens; if `name` is given, prefer an occurrence in the same sentence
    as the name."""
    hits = [i for i in range(len(tokens) - len(answer) + 1) if tokens[i:i + len(answer)] == answer]
    if not hits:
        return None
    if name:
        sent_id = np.cumsum([t == "." for t in tokens])
        name_sents = {sent_id[i] for i in range(len(tokens) - len(name) + 1) if tokens[i:i + len(name)] == name}
        good = [h for h in hits if sent_id[h] in name_sents]
        if good:
            return good[0], good[0] + len(answer) - 1
    return hits[0], hits[0] + len(answer) - 1


def make_squad(people: list[dict], per_person: int = 3, unanswerable: float = 0.0, distractors: float = 0.3,
               seed: int = 0, wrong_passage: float = 0.0):
    """Examples {question, context, answer (text or ''), span (start, end) or None}. A fraction
    `unanswerable` of questions ask about a fact the passage leaves out (SQuAD 2.0 style); a fraction
    `wrong_passage` come with another person's biography, as a retriever might return."""
    rng = random.Random(seed)
    out = []
    for p in people:
        for _ in range(per_person):
            rel = rng.choice(list(RELATIONS))
            no_answer = rng.random() < unanswerable
            other = rng.choice(people) if rng.random() < distractors else None
            if other is not None and other["name"] == p["name"]:
                other = None
            ctx = passage_for(p, rng, drop=rel if no_answer else None, distractor=other)
            if not no_answer and rng.random() < wrong_passage:
                ctx = passage_for(rng.choice([o for o in people if o["name"] != p["name"]]), rng)
                no_answer = True
            q = rng.choice(RELATIONS[rel][1]).format(p=p["name"])
            toks = tokenize(ctx)
            if no_answer:
                out.append({"question": q, "context": ctx, "answer": "", "span": None, "rel": rel, "name": p["name"]})
            else:
                span = find_span(toks, tokenize(p[rel]), tokenize(p["name"]))
                out.append({"question": q, "context": ctx, "answer": p[rel], "span": span, "rel": rel, "name": p["name"]})
    return out


# ---------------------------------------------------------------- metrics (SQuAD)
def normalize_answer(s: str) -> str:
    """SQuAD normalisation: lower case, remove punctuation and articles, collapse whitespace."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred: str, gold: str) -> float:
    return float(normalize_answer(pred) == normalize_answer(gold))


def f1_score(pred: str, gold: str) -> float:
    """Token-level F1 between normalised answers; both empty counts as 1 (a correct abstention)."""
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    if not p or not g:
        return float(p == g)
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec)


# ---------------------------------------------------------------- the reader
PAD, UNK, SEP, CLS = 0, 1, 2, 3


class QAVocab:
    def __init__(self, examples):
        words = sorted({w for e in examples for w in tokenize(e["question"]) + tokenize(e["context"])})
        self.itos = ["<pad>", "<unk>", "<sep>", "<cls>"] + words
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def ids(self, toks):
        return [self.stoi.get(t, UNK) for t in toks]


def encode(ex, vocab: QAVocab, max_len: int = 96):
    """[CLS] question [SEP] context. Returns ids, the offset of the context, a segment vector and the
    answer positions in the joint sequence (both pointing at [CLS], position 0, for no answer)."""
    q, c = tokenize(ex["question"]), tokenize(ex["context"])
    ids = [CLS] + vocab.ids(q) + [SEP] + vocab.ids(c)
    off = len(q) + 2
    ids = ids[:max_len]
    seg = [0] * off + [1] * (len(ids) - off)
    if ex["span"] is None:
        s = e = 0
    else:
        s, e = ex["span"][0] + off, ex["span"][1] + off
    return ids, off, seg, s, e


class Reader(nn.Module):
    """Embeddings (word, position, segment), a small Transformer encoder, and two linear heads that give
    every position a start score and an end score. Position 0 ([CLS]) stands for 'no answer'."""

    def __init__(self, vocab_size: int, d: int = 64, layers: int = 2, heads: int = 4, max_len: int = 96):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d, padding_idx=PAD)
        self.pos = nn.Embedding(max_len, d)
        self.seg = nn.Embedding(2, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.1, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.start = nn.Linear(d, 1)
        self.end = nn.Linear(d, 1)

    def forward(self, ids, seg):
        h = self.emb(ids) + self.pos(torch.arange(ids.shape[1]))[None] + self.seg(seg)
        h = self.enc(h, src_key_padding_mask=ids == PAD)
        mask = ids == PAD
        return self.start(h).squeeze(-1).masked_fill(mask, -1e9), self.end(h).squeeze(-1).masked_fill(mask, -1e9)


def batchify(encoded):
    L = max(len(x[0]) for x in encoded)
    ids = torch.tensor([x[0] + [PAD] * (L - len(x[0])) for x in encoded])
    seg = torch.tensor([x[2] + [1] * (L - len(x[2])) for x in encoded])
    s = torch.tensor([x[3] for x in encoded])
    e = torch.tensor([x[4] for x in encoded])
    return ids, seg, s, e


def train_reader(examples, vocab: QAVocab, epochs: int = 10, batch: int = 64, lr: float = 2e-3, seed: int = 0,
                 word_dropout: float = 0.1) -> Reader:
    """Cross-entropy on start and end positions. Word dropout replaces random context words by <unk>, so
    the reader learns to answer from structure and can copy words it never saw."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = Reader(len(vocab.itos))
    opt = torch.optim.AdamW(model.parameters(), lr, weight_decay=0.01)
    enc = [encode(e, vocab) for e in examples]
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(epochs):
        rng.shuffle(enc)
        model.train()
        for i in range(0, len(enc), batch):
            ids, seg, s, e = batchify(enc[i:i + batch])
            if word_dropout:
                drop = (torch.rand(ids.shape) < word_dropout) & (seg == 1) & (ids > CLS)
                ids = ids.masked_fill(drop, UNK)
            ls, le = model(ids, seg)
            loss = loss_fn(ls, s) + loss_fn(le, e)
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model


def best_span(start: np.ndarray, end: np.ndarray, off: int, n: int, max_answer_len: int = 4):
    """The context span (i, j), i <= j < i + max_answer_len, maximising start[i] + end[j], and its score.
    Searching all pairs instead of taking the two argmaxes separately avoids end-before-start spans."""
    best, arg = -np.inf, (off, off)
    for i in range(off, n):
        for j in range(i, min(i + max_answer_len, n)):
            if start[i] + end[j] > best:
                best, arg = start[i] + end[j], (i, j)
    return arg, best


@torch.no_grad()
def predict(model: Reader, vocab: QAVocab, examples, null_threshold: float | None = None, independent: bool = False):
    """Answer text for each example. With null_threshold, answer '' when the no-answer score
    start[0] + end[0] beats the best span score by more than the threshold."""
    out = []
    for i in range(0, len(examples), 128):
        chunk = examples[i:i + 128]
        enc = [encode(e, vocab) for e in chunk]
        ids, seg, _, _ = batchify(enc)
        ls, le = model(ids, seg)
        for k, (ex, (x, off, _, _, _)) in enumerate(zip(chunk, enc)):
            st, en = ls[k].numpy(), le[k].numpy()
            toks = tokenize(ex["context"])
            n = len(x)
            if independent:
                a, b = off + int(st[off:n].argmax()), off + int(en[off:n].argmax())
                score = st[a] + en[b]
            else:
                (a, b), score = best_span(st, en, off, n)
            if null_threshold is not None and st[0] + en[0] - score > null_threshold:
                out.append("")
            elif b < a:
                out.append("")
            else:
                out.append(" ".join(toks[a - off:b - off + 1]))
    return out


def evaluate(preds, examples):
    em = np.mean([exact_match(p, e["answer"]) for p, e in zip(preds, examples)])
    f1 = np.mean([f1_score(p, e["answer"]) for p, e in zip(preds, examples)])
    return float(em), float(f1)


# ---------------------------------------------------------------- retrieval
class BM25:
    """Okapi BM25: score(q, d) = sum over query terms of idf(t) * tf (k1 + 1) / (tf + k1 (1 - b + b |d| / avgdl))."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.avgdl = np.mean([len(d) for d in docs])
        df = Counter(t for d in docs for t in set(d))
        N = len(docs)
        self.idf = {t: math.log(1 + (N - n + 0.5) / (n + 0.5)) for t, n in df.items()}
        self.tf = [Counter(d) for d in docs]

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(len(self.docs))
        for t in set(query):
            if t not in self.idf:
                continue
            for i, tf in enumerate(self.tf):
                f = tf.get(t, 0)
                if f:
                    out[i] += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(self.docs[i]) / self.avgdl))
        return out

    def top(self, query: list[str], k: int) -> list[int]:
        return list(np.argsort(-self.scores(query), kind="stable")[:k])


STOP = {"what", "where", "when", "which", "who", "does", "do", "is", "was", "the", "of", "in", "a", "for", "on", "?"}


def open_domain_answer(model: Reader, vocab: QAVocab, bm25: BM25, passages: list[str], question: str, k: int = 3,
                       use_null: bool = False, retrieval_weight: float = 0.0):
    """Retrieve the top-k passages for the question, read each, and return the answer whose score is highest
    across passages, with the index of the passage it came from. The score is the raw span score, or, with
    use_null, the span score minus the passage's no-answer score: a reader trained to abstain can then say
    'this passage is about someone else', which makes scores comparable across passages. retrieval_weight
    adds that multiple of the passage's BM25 score, combining the evidence of both stages."""
    q = [t for t in tokenize(question) if t not in STOP]
    best = ("", -np.inf, -1)
    ret = bm25.scores(q)
    for idx in bm25.top(q, k):
        ex = {"question": question, "context": passages[idx], "span": None, "answer": ""}
        x, off, seg, _, _ = encode(ex, vocab)
        with torch.no_grad():
            ls, le = model(torch.tensor([x]), torch.tensor([seg]))
        (a, b), score = best_span(ls[0].numpy(), le[0].numpy(), off, len(x))
        if use_null:
            score -= float(ls[0, 0] + le[0, 0])
        score += retrieval_weight * ret[idx]
        if score > best[1]:
            toks = tokenize(passages[idx])
            best = (" ".join(toks[a - off:b - off + 1]), score, idx)
    return best[0], best[2]
