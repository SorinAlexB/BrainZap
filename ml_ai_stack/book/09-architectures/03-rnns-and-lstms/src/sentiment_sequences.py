"""A synthetic sentiment task where word order matters, and an LSTM classifier for it.

Reviews are short sequences of word ids. Three kinds exist:
  plain      one sentiment word among neutral filler,
  negation   "not W" flips the polarity of W,
  contrast   "A but B" is decided by B alone.
A bag-of-words model sees only which words occur, so it cannot tell "not bad" from "bad not".
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

POSITIVE = ["good", "great", "nice", "lovely", "superb", "fine"]
NEGATIVE = ["bad", "awful", "poor", "dull", "weak", "slow"]
NEUTRAL = ["the", "film", "was", "plot", "actor", "story", "really", "so", "and", "a"]
SPECIAL = ["<pad>", "not", "but"]
VOCAB = SPECIAL + POSITIVE + NEGATIVE + NEUTRAL
WORD_ID = {w: i for i, w in enumerate(VOCAB)}
PAD = 0
MAX_LEN = 12
KINDS = ("plain", "negation", "contrast")


def polarity(word: str) -> int:
    return 1 if word in POSITIVE else -1


def make_review(rng: np.random.Generator, kind: str) -> tuple[list[str], int]:
    """One review as a list of words, and its label (1 positive, 0 negative)."""
    filler = lambda: list(rng.choice(NEUTRAL, rng.integers(1, 4)))
    sentiment = lambda: str(rng.choice(POSITIVE + NEGATIVE))
    if kind == "plain":
        w = sentiment()
        words, y = filler() + [w] + filler(), polarity(w)
    elif kind == "negation":
        w = sentiment()
        words, y = filler() + ["not", w] + filler(), -polarity(w)
    else:
        a, b = sentiment(), sentiment()
        words, y = filler() + [a, "but", b] + filler(), polarity(b)
    return words[:MAX_LEN], int(y > 0)


def make_dataset(n: int, seed: int, kinds=KINDS):
    """Returns ids (n, MAX_LEN) padded with 0, lengths (n,), labels (n,), and the kind of each review."""
    rng = np.random.default_rng(seed)
    ids = np.zeros((n, MAX_LEN), dtype=np.int64)
    lengths = np.zeros(n, dtype=np.int64)
    labels = np.zeros(n, dtype=np.int64)
    which = np.array([kinds[i] for i in rng.integers(0, len(kinds), n)])
    for i, kind in enumerate(which):
        words, labels[i] = make_review(rng, kind)
        ids[i, :len(words)] = [WORD_ID[w] for w in words]
        lengths[i] = len(words)
    return ids, lengths, labels, which


def bag_of_words(ids: np.ndarray) -> np.ndarray:
    """Word counts, shape (n, vocabulary size); the padding column is dropped."""
    counts = np.zeros((ids.shape[0], len(VOCAB)))
    for row, r in enumerate(ids):
        np.add.at(counts[row], r[r != PAD], 1.0)
    return counts[:, 1:]


class LSTMSentiment(nn.Module):
    """Embedding, then an LSTM read with packed sequences, then a linear head on the last hidden state."""

    def __init__(self, vocab_size: int = len(VOCAB), emb: int = 16, hidden: int = 32):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, emb, padding_idx=PAD)
        self.lstm = nn.LSTM(emb, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        packed = nn.utils.rnn.pack_padded_sequence(self.embed(ids), lengths.cpu(), batch_first=True,
                                                   enforce_sorted=False)
        _, (h_last, _) = self.lstm(packed)               # h_last: (1, batch, hidden), the state at each true end
        return self.head(h_last[0]).squeeze(1)


def train_lstm(ids, lengths, labels, epochs: int = 25, batch: int = 64, lr: float = 5e-3, seed: int = 0) -> LSTMSentiment:
    torch.manual_seed(seed)
    model = LSTMSentiment()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    X, L, y = torch.tensor(ids), torch.tensor(lengths), torch.tensor(labels, dtype=torch.float32)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(y), generator=g)
        for s in range(0, len(y), batch):
            b = perm[s:s + batch]
            loss = nn.functional.binary_cross_entropy_with_logits(model(X[b], L[b]), y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


@torch.no_grad()
def lstm_predict(model: LSTMSentiment, ids, lengths) -> np.ndarray:
    return (model(torch.tensor(ids), torch.tensor(lengths)) > 0).numpy().astype(int)
