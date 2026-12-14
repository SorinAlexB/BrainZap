"""Token classification and named-entity recognition on a toy language (chapter 12.21).

Sentences mix function words with invented names. A name is one or two word pieces (WordPiece style, with a
"##" prefix on continuation pieces) and can be a person, an organisation or a location, so the type of an
unseen name has to come from its context.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

_BERT_SRC = Path(__file__).resolve().parents[2] / "03-encoder-models-bert" / "src"
if str(_BERT_SRC) not in sys.path:
    sys.path.append(str(_BERT_SRC))

import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402

from bert_mini import BertConfig, Encoder, MaskedLM, train_mlm  # noqa: E402,F401

IGNORE = -100
ENTITY_TYPES = ["PER", "ORG", "LOC", "MISC"]
TAGS = ["O"] + [f"{p}-{t}" for t in ENTITY_TYPES for p in ("B", "I")]
TAG_ID = {t: i for i, t in enumerate(TAGS)}

# Name pieces. A name is a head piece, optionally followed by a continuation piece ("##x").
_HEADS = ["mar", "tel", "bro", "kan", "vor", "lin", "sar", "dun", "pel", "oxa", "rin", "fen", "gal", "hux", "jor",
          "mon", "nev", "qui", "ros", "tav", "ulm", "wes", "yar", "zeb", "bel", "cor", "dra", "eld", "fal", "gor"]
_TAILS = ["den", "ska", "vik", "lor", "tos", "mir", "ane", "bury", "wick", "ford"]
NAMES = [h + t for h in _HEADS for t in _TAILS[:2]] + _HEADS[:10]      # 70 names; the last 10 are one piece
FUNCTION_WORDS = ["works", "at", "in", "met", "said", "lives", "with", "the", "and", "visited", "joined", "from",
                  "reported", "today", "new", "port", "labs", "group", "bank", "stocks", "fell", "rose", "is", "cold",
                  "a", "company", "city", "company", "told", "."]
MISC_WORDS = ["zorian", "blenic", "quaran", "tavish"]                 # adjectives of origin, tagged MISC


def pieces(word: str) -> list[str]:
    """WordPiece-style split: a name is a head piece and an optional ##tail piece; other words are one piece."""
    if word in NAMES:
        for t in _TAILS:
            if word.endswith(t) and word[:-len(t)] in _HEADS:
                return [word[:-len(t)], "##" + t]
    return [word]


class NerVocab:
    SPECIALS = ["[PAD]", "[CLS]", "[SEP]", "[MASK]", "[UNK]"]

    def __init__(self):
        toks = set()
        for w in NAMES + FUNCTION_WORDS + MISC_WORDS:
            toks.update(pieces(w))
        self.itos = self.SPECIALS + sorted(toks)
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.pad, self.cls, self.sep, self.mask, self.unk = range(5)

    def __len__(self) -> int:
        return len(self.itos)

    def encode_words(self, words: list[str], max_len: int = 24) -> tuple[list[int], list[int]]:
        """Token ids [CLS] pieces [SEP] (padded) and, for each token, the index of the word it belongs to (-1 for
        [CLS], [SEP] and padding)."""
        ids, word_of = [self.cls], [-1]
        for k, w in enumerate(words):
            for p in pieces(w):
                ids.append(self.stoi.get(p, self.unk))
                word_of.append(k)
        ids, word_of = ids[:max_len - 1] + [self.sep], word_of[:max_len - 1] + [-1]
        pad = max_len - len(ids)
        return ids + [self.pad] * pad, word_of + [-1] * pad


# --------------------------------------------------------------------------- spans and tags

Span = tuple[int, int, str]          # (start word, end word inclusive, type)


def spans_to_bio(n_words: int, spans: list[Span]) -> list[str]:
    """IOB2 tags: the first word of an entity is B-TYPE, the following ones I-TYPE, everything else O."""
    tags = ["O"] * n_words
    for s, e, t in spans:
        tags[s] = f"B-{t}"
        for k in range(s + 1, e + 1):
            tags[k] = f"I-{t}"
    return tags


def bio_to_spans(tags: list[str]) -> list[Span]:
    """Read entity spans back from tags. An I-X after O or after a different type starts a new span (lenient reading,
    as in conlleval), so an invalid sequence still yields spans."""
    spans, start, kind = [], None, None
    for i, tag in enumerate(tags + ["O"]):
        prefix, _, t = tag.partition("-")
        if start is not None and (prefix in {"O", "B"} or t != kind):
            spans.append((start, i - 1, kind))
            start, kind = None, None
        if prefix == "B" or (prefix == "I" and start is None):
            start, kind = i, t
    return spans


def align_labels(word_tags: list[str], word_of: list[int], label_all_pieces: bool = True) -> list[int]:
    """Subword label alignment. [CLS], [SEP] and padding get -100. The first piece of a word gets the word's tag.
    A later piece gets I-TYPE for an entity word (O stays O) if label_all_pieces, else -100."""
    out, seen = [], set()
    for w in word_of:
        if w < 0:
            out.append(IGNORE)
        elif w not in seen:
            seen.add(w)
            out.append(TAG_ID[word_tags[w]])
        elif not label_all_pieces:
            out.append(IGNORE)
        else:
            tag = word_tags[w]
            out.append(TAG_ID["I-" + tag[2:]] if tag != "O" else TAG_ID["O"])
    return out


# --------------------------------------------------------------------------- data

def _name_phrase(rng: random.Random, names: list[str], kind: str):
    """(words, type) for an entity of the given kind."""
    n = rng.choice(names)
    if kind == "PER":
        return [n, rng.choice(names)], "PER"
    if kind == "ORG":
        return [n, rng.choice(["labs", "group", "bank"])], "ORG"
    if kind == "LOC":
        return ([rng.choice(["new", "port"]), n] if rng.random() < 0.35 else [n]), "LOC"
    return [rng.choice(MISC_WORDS)], "MISC"


_TEMPLATES = [
    ["PER", "works", "at", "ORG", "in", "LOC", "."],
    ["PER", "met", "PER", "in", "LOC", "today", "."],
    ["the", "ORG", "said", "MISC", "stocks", "fell", "."],
    ["PER", "lives", "in", "LOC", "with", "PER", "."],
    ["ORG", "reported", "that", "LOC", "is", "cold", "today", "."],
    ["PER", "joined", "ORG", "from", "LOC", "."],
    ["PER", "told", "the", "company", "that", "MISC", "stocks", "rose", "."],
    ["PER", "visited", "LOC", "and", "LOC", "."],
]


def make_ner_data(n: int, names: list[str], seed: int = 0) -> list[tuple[list[str], list[Span]]]:
    """n sentences, each (words, entity spans), with entity names drawn from `names`."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        template = rng.choice(_TEMPLATES)
        words, spans = [], []
        for slot in template:
            if slot in ENTITY_TYPES:
                ph, t = _name_phrase(rng, names, slot)
                spans.append((len(words), len(words) + len(ph) - 1, t))
                words.extend(ph)
            else:
                words.append(slot)
        out.append((words, spans))
    return out


def encode_ner(data, vocab: NerVocab, label_all_pieces: bool = True, max_len: int = 24):
    """Tensors: token ids, labels (with -100), and the word index of each token."""
    X, Y, W = [], [], []
    for words, spans in data:
        ids, word_of = vocab.encode_words(words, max_len)
        X.append(ids)
        W.append(word_of)
        Y.append(align_labels(spans_to_bio(len(words), spans), word_of, label_all_pieces))
    return torch.tensor(X), torch.tensor(Y), torch.tensor(W)


# --------------------------------------------------------------------------- metrics

def entity_f1(gold: list[list[Span]], pred: list[list[Span]]) -> dict[str, float]:
    """Exact-match entity precision, recall and F1 over a corpus: a predicted span counts only if its start, end and
    type all equal a gold span of the same sentence."""
    tp = sum(len(set(g) & set(p)) for g, p in zip(gold, pred))
    n_pred, n_gold = sum(len(set(p)) for p in pred), sum(len(set(g)) for g in gold)
    prec = tp / n_pred if n_pred else 0.0
    rec = tp / n_gold if n_gold else 0.0
    return {"precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0}


def token_accuracy(gold_tags: list[list[str]], pred_tags: list[list[str]]) -> float:
    pairs = [(g, p) for gs, ps in zip(gold_tags, pred_tags) for g, p in zip(gs, ps)]
    return sum(g == p for g, p in pairs) / len(pairs)


# --------------------------------------------------------------------------- model and decoding

class TokenClassifier(nn.Module):
    """An encoder plus one linear layer applied to every token vector."""

    def __init__(self, encoder: Encoder, n_tags: int = len(TAGS), freeze_encoder: bool = False):
        super().__init__()
        self.encoder, self.freeze = encoder, freeze_encoder
        self.head = nn.Linear(encoder.cfg.d_model, n_tags)
        if freeze_encoder:
            for p in encoder.parameters():
                p.requires_grad = False

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        if self.freeze:
            with torch.no_grad():
                h = self.encoder(ids)
        else:
            h = self.encoder(ids)
        return self.head(h)                                    # (B, T, n_tags)


def token_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Cross-entropy over tokens, skipping positions labelled -100."""
    return F.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=IGNORE)


def train_token_classifier(model: TokenClassifier, X: torch.Tensor, Y: torch.Tensor, steps: int, batch: int = 32,
                           lr: float = 1e-3, seed: int = 0) -> list[float]:
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    losses = []
    for _ in range(steps):
        model.train()
        i = torch.randint(0, len(X), (min(batch, len(X)),), generator=g)
        loss = token_loss(model(X[i]), Y[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


def transition_mask() -> torch.Tensor:
    """allowed[i, j] is True if tag j may follow tag i in IOB2: I-X only after B-X or I-X."""
    n = len(TAGS)
    allowed = torch.ones(n, n, dtype=torch.bool)
    for j, tj in enumerate(TAGS):
        if tj.startswith("I-"):
            for i, ti in enumerate(TAGS):
                allowed[i, j] = ti[2:] == tj[2:] and ti != "O"
    return allowed


def start_mask() -> torch.Tensor:
    """A sequence may not start with an I- tag."""
    return torch.tensor([not t.startswith("I-") for t in TAGS])


def viterbi(log_probs: torch.Tensor, allowed: torch.Tensor, start_ok: torch.Tensor) -> list[int]:
    """The best-scoring tag sequence for one sentence (T, n_tags) of log-probabilities with forbidden transitions
    removed. The score of a sequence is the sum of its token log-probabilities."""
    T, n = log_probs.shape
    neg = -1e9
    trans = torch.where(allowed, torch.zeros(n, n), torch.full((n, n), neg))
    score = log_probs[0] + torch.where(start_ok, torch.zeros(n), torch.full((n,), neg))
    back = []
    for t in range(1, T):
        cand = score.unsqueeze(1) + trans                      # (prev, next)
        best, arg = cand.max(0)
        back.append(arg)
        score = best + log_probs[t]
    path = [int(score.argmax())]
    for arg in reversed(back):
        path.append(int(arg[path[-1]]))
    return path[::-1]


@torch.no_grad()
def predict_word_tags(model: TokenClassifier, X: torch.Tensor, W: torch.Tensor, constrained: bool = False) -> list[list[str]]:
    """Tags per word, read from the first piece of each word. With constrained=True each sentence is decoded with
    Viterbi under the IOB2 transition mask (over the first-piece positions)."""
    model.eval()
    logp = F.log_softmax(model(X), dim=-1)
    allowed, start_ok = transition_mask(), start_mask()
    out = []
    for r in range(len(X)):
        w = W[r]
        first = [int((w == k).nonzero()[0]) for k in range(int(w.max()) + 1)]
        lp = logp[r][first]
        path = viterbi(lp, allowed, start_ok) if constrained else lp.argmax(-1).tolist()
        out.append([TAGS[i] for i in path])
    return out


def count_invalid_transitions(tags: list[str]) -> int:
    """Number of positions where an I-X tag does not follow B-X or I-X (a sequence starting with I- counts too)."""
    bad = 0
    prev = "O"
    for t in tags:
        if t.startswith("I-") and (prev == "O" or prev[2:] != t[2:]):
            bad += 1
        prev = t
    return bad
