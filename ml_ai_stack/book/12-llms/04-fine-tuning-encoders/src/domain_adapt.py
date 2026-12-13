"""Domain-adaptive continued pretraining and whole-word masking (chapter 12.4, Step 10).

A second toy domain (law, medicine, finance) has words the general encoder never saw. We extend the
encoder's vocabulary, continue masked-language-model training on unlabelled domain text, and compare
with fine-tuning the general encoder directly. The second half builds a subword version of the toy
language and compares token masking with whole-word masking.
"""
from __future__ import annotations

import copy
import random

import torch
from torch import nn

from encoder_finetune import BertConfig, Encoder, MaskedLM, SequenceClassifier, WordVocab, corpus  # noqa: F401
from toy_topics import ALL_WORDS, FILLERS

DOMAIN_TOPICS: dict[str, dict[str, list[tuple[str, str]]]] = {
    "law": {
        "noun": [("judge", "magistrate"), ("court", "tribunal"), ("lawyer", "attorney"), ("verdict", "ruling"),
                 ("contract", "agreement"), ("jury", "panel")],
        "verb": [("sues", "prosecutes"), ("signs", "endorses"), ("rules", "decides"), ("appeals", "petitions")],
        "adj": [("legal", "lawful"), ("guilty", "culpable"), ("binding", "enforceable")],
    },
    "medicine": {
        "noun": [("doctor", "physician"), ("nurse", "carer"), ("patient", "invalid"), ("clinic", "surgery"),
                 ("pill", "tablet"), ("wound", "injury")],
        "verb": [("heals", "cures"), ("treats", "tends"), ("tests", "examines"), ("injects", "vaccinates")],
        "adj": [("sick", "ill"), ("healthy", "fit"), ("sore", "painful")],
    },
    "finance": {
        "noun": [("bank", "lender"), ("loan", "credit"), ("stock", "share"), ("tax", "levy"),
                 ("price", "cost"), ("fund", "trust")],
        "verb": [("pays", "settles"), ("saves", "hoards"), ("buys", "purchases"), ("sells", "trades")],
        "adj": [("rich", "wealthy"), ("cheap", "inexpensive"), ("risky", "unsafe")],
    },
}
DOMAIN_NAMES = list(DOMAIN_TOPICS)
DOMAIN_WORDS = sorted({w for parts in DOMAIN_TOPICS.values() for pairs in parts.values() for p in pairs for w in p})


def domain_vocab() -> WordVocab:
    """The general vocabulary plus every domain word (special tokens keep ids 0-4)."""
    return WordVocab(sorted(set(ALL_WORDS) | set(DOMAIN_WORDS)))


def domain_sentence(rng: random.Random, topic: str, side: str | None = None) -> list[str]:
    """A sentence in the same three frames as the general language, with words of a domain topic."""
    def w(pos: str) -> str:
        a, b = rng.choice(DOMAIN_TOPICS[topic][pos])
        return a if side == "a" else b if side == "b" else rng.choice((a, b))
    form = rng.randrange(3)
    if form == 0:
        words = ["the", w("adj"), w("noun"), w("verb"), "the", w("noun")]
    elif form == 1:
        words = ["the", w("noun"), w("verb"), rng.choice(["with", "near"]), "the", w("adj"), w("noun")]
    else:
        words = ["the", w("noun"), "and", "the", w("noun"), w("verb")]
    if rng.random() < 0.5:
        words.append(rng.choice(FILLERS))
    return words


def domain_corpus(n: int, seed: int = 0, side: str | None = None) -> tuple[list[list[str]], list[int]]:
    """n domain sentences with uniformly random topic labels 0..2."""
    rng = random.Random(seed)
    sents, labels = [], []
    for _ in range(n):
        t = rng.randrange(len(DOMAIN_NAMES))
        sents.append(domain_sentence(rng, DOMAIN_NAMES[t], side))
        labels.append(t)
    return sents, labels


def extend_mlm(mlm: MaskedLM, old: WordVocab, new: WordVocab, seed: int = 0) -> MaskedLM:
    """A masked LM over the larger vocabulary. Rows of known words are copied; rows of new words start random."""
    cfg = copy.copy(mlm.encoder.cfg)
    cfg.vocab_size = len(new)
    torch.manual_seed(seed)
    out = MaskedLM(cfg, mlm.encoder.pad_id)
    out.encoder.load_state_dict({k: v for k, v in mlm.encoder.state_dict().items() if k != "tok.weight"}, strict=False)
    out.transform.load_state_dict(mlm.transform.state_dict())
    with torch.no_grad():
        for w, i in old.stoi.items():
            out.encoder.tok.weight[new.stoi[w]] = mlm.encoder.tok.weight[i]
            out.bias[new.stoi[w]] = mlm.bias[i]
    return out


@torch.no_grad()
def fill_mask(mlm: MaskedLM, vocab: WordVocab, words: list[str], top: int = 5, max_len: int = 12) -> list[str]:
    """Top predictions for the single word written as '[MASK]' in `words` (specials and the sentence itself excluded)."""
    ids = torch.tensor([vocab.encode(words, max_len)])
    mlm.eval()
    logits = mlm(ids)[0, words.index("[MASK]") + 1]
    logits[:5] = float("-inf")
    return [vocab.itos[i] for i in logits.topk(top).indices.tolist()]


# --------------------------------------------------------------------------- subwords and whole-word masking

def split_word(word: str) -> list[str]:
    """A WordPiece-style split of a toy word: a verb ending in 's' is stem + '##s'; other words of 6+ letters
    are cut in the middle; shorter words stay whole. Continuation pieces start with '##'."""
    if len(word) > 4 and word.endswith("s"):
        return [word[:-1], "##s"]
    if len(word) >= 6:
        h = len(word) // 2
        return [word[:h], "##" + word[h:]]
    return [word]


class PieceVocab:
    """Vocabulary of word pieces, with the same five special tokens as WordVocab."""

    SPECIALS = WordVocab.SPECIALS

    def __init__(self, words: list[str]):
        pieces = sorted({p for w in words for p in split_word(w)})
        self.itos = self.SPECIALS + pieces
        self.stoi = {p: i for i, p in enumerate(self.itos)}
        self.pad, self.cls, self.sep, self.mask, self.unk = range(5)

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, words: list[str], max_len: int) -> tuple[list[int], list[int]]:
        """(piece ids, word index of every position; -1 for [CLS], [SEP] and padding), both of length max_len."""
        ids, wid = [self.cls], [-1]
        for k, w in enumerate(words):
            for p in split_word(w):
                ids.append(self.stoi.get(p, self.unk))
                wid.append(k)
        ids, wid = ids[:max_len - 1] + [self.sep], wid[:max_len - 1] + [-1]
        pad = max_len - len(ids)
        return ids + [self.pad] * pad, wid + [-1] * pad


def whole_word_mask(ids: torch.Tensor, word_ids: torch.Tensor, mask_id: int, vocab_size: int, n_special: int,
                    generator: torch.Generator, p: float = 0.15) -> tuple[torch.Tensor, torch.Tensor]:
    """Choose whole words with probability p (so a fraction p of tokens in expectation) and corrupt every piece of
    a chosen word: 80% [MASK], 10% random piece, 10% unchanged (decided per piece, as in BERT).
    Returns (corrupted ids, labels with -100 outside chosen positions)."""
    B, T = ids.shape
    chosen = torch.zeros(B, T, dtype=torch.bool)
    draws = torch.rand(B, T, generator=generator)
    for b in range(B):
        for w in word_ids[b].unique().tolist():
            if w < 0:
                continue
            pos = word_ids[b] == w
            chosen[b, pos] = draws[b, pos.nonzero()[0, 0]] < p     # one draw per word: its first piece
    labels = torch.where(chosen, ids, torch.full_like(ids, -100))
    r = torch.rand(B, T, generator=generator)
    corrupted = ids.clone()
    corrupted[chosen & (r < 0.8)] = mask_id
    rnd = chosen & (r >= 0.8) & (r < 0.9)
    corrupted[rnd] = torch.randint(n_special, vocab_size, (int(rnd.sum()),), generator=generator)
    return corrupted, labels


def train_mlm_pieces(model: MaskedLM, ids: torch.Tensor, word_ids: torch.Tensor, whole_word: bool, steps: int,
                     n_special: int = 5, mask_id: int = 3, batch: int = 64, lr: float = 2e-3, seed: int = 0,
                     eval_data: tuple[torch.Tensor, torch.Tensor] | None = None, eval_every: int = 100) -> list[tuple[int, float, float]]:
    """MLM training with token masking (whole_word=False) or whole-word masking, same budget either way.
    Every `eval_every` steps, if eval_data is given, records (step, held-out whole-word loss, whole-word accuracy)."""
    from bert_mini import mask_tokens, mlm_loss
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    V = model.encoder.cfg.vocab_size
    curve = []
    for step in range(1, steps + 1):
        i = torch.randint(0, len(ids), (batch,), generator=g)
        if whole_word:
            corrupted, labels = whole_word_mask(ids[i], word_ids[i], mask_id, V, n_special, g)
        else:
            corrupted, labels = mask_tokens(ids[i], mask_id, V, list(range(n_special)), g)
        model.train()
        loss = mlm_loss(model, corrupted, labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if eval_data is not None and step % eval_every == 0:
            curve.append((step, *whole_word_eval(model, *eval_data, mask_id)))
    return curve


@torch.no_grad()
def whole_word_eval(model: MaskedLM, ids: torch.Tensor, word_ids: torch.Tensor, mask_id: int = 3,
                    seed: int = 7) -> tuple[float, float]:
    """Hold out one random word per sentence, mask ALL its pieces, and return (cross-entropy per piece,
    share of words whose every piece is predicted right)."""
    g = torch.Generator().manual_seed(seed)
    model.eval()
    corrupted = ids.clone()
    labels = torch.full_like(ids, -100)
    chosen_words = []
    for b in range(len(ids)):
        words = [w for w in word_ids[b].unique().tolist() if w >= 0]
        w = words[int(torch.randint(len(words), (1,), generator=g))]
        chosen_words.append(w)
        pos = word_ids[b] == w
        corrupted[b, pos] = mask_id
        labels[b, pos] = ids[b, pos]
    logits = model(corrupted)
    loss = nn.functional.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=-100).item()
    pred = logits.argmax(-1)
    ok = sum(int(bool((pred[b, word_ids[b] == w] == ids[b, word_ids[b] == w]).all())) for b, w in enumerate(chosen_words))
    return loss, ok / len(ids)
