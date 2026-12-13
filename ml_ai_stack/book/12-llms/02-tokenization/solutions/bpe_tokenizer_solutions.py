"""Reference solutions for the chapter 12.2 exercises.

Exercise 1 (by hand). Chunks cat x4, cats x3, hat x5. Pair counts:
c-a 7, a-t 12, t-s 3, h-a 5. Merge 1 is "at" (12). Recount: c-at 7, at-s 3,
h-at 5, so merge 2 is "cat" (7). After two merges: cat = [cat],
cats = [cat, s], hat = [h, at].

Exercise 2 (bytes). "hello" is 5 bytes, "naïve" 6 (ï is 2 bytes), "日本" 6,
"🦊" 4. A byte-level tokenizer never needs more tokens than bytes, so these are
the worst cases; merges can only shorten them.
"""
from __future__ import annotations

from collections import Counter

import torch

from bpe_tokenizer import ByteBPE, merge, pair_counts


def train_merges_strings(word_counts: dict[str, int], n_merges: int) -> list[str]:
    """Exercise 1: run BPE on {word: count} and return the merged strings in order."""
    tok = ByteBPE()
    chunks = Counter({tuple(w.encode("utf-8")): c for w, c in word_counts.items()})
    out = []
    for i in range(n_merges):
        counts = pair_counts(chunks)
        if not counts:
            break
        best = max(counts, key=lambda p: (counts[p], -p[0], -p[1]))
        tok.vocab[256 + i] = tok.vocab[best[0]] + tok.vocab[best[1]]
        out.append(tok.vocab[256 + i].decode("utf-8"))
        chunks = Counter({tuple(merge(ids, best, 256 + i)): f for ids, f in chunks.items()})
    return out


def naive_encode(tok: ByteBPE, chunk: str) -> list[int]:
    """Exercise 3: apply every learned merge, in training order, to the chunk's bytes.

    This is slower than merging by rank (it loops over all merges) but gives the
    same ids. The parts of merge r have ids below r, so applying merge r can never
    create a pair with a lower rank than r; therefore the lowest-rank pair present
    in a chunk is always the next training-order merge that applies.
    """
    ids = list(chunk.encode("utf-8"))
    for pair, new_id in tok.merges.items():
        ids = merge(ids, pair, new_id)
    return ids


def sliding_windows(ids: list[int], context: int, stride: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Exercise 4: (input, target) training pairs; target is input shifted by one token.

    stride = context: no overlap, about N / context windows. stride = 1: windows
    overlap in context - 1 tokens, about N windows, and each token is a target
    (and an input) in up to context different windows.
    """
    xs, ys = [], []
    for start in range(0, len(ids) - context, stride):
        xs.append(ids[start:start + context])
        ys.append(ids[start + 1:start + context + 1])
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


class StreamingDecoder:
    """Exercise 5: feed token ids one at a time; get back only complete characters."""

    def __init__(self, tok: ByteBPE):
        self.tok = tok
        self.buffer = b""

    def push(self, token_id: int) -> str:
        inverse_special = {i: s.encode("utf-8") for s, i in self.tok.special.items()}
        self.buffer += inverse_special.get(token_id, self.tok.vocab.get(token_id, b""))
        # Find the longest prefix that is valid UTF-8; keep the rest for later.
        for cut in range(len(self.buffer), max(len(self.buffer) - 4, -1), -1):
            try:
                text = self.buffer[:cut].decode("utf-8")
            except UnicodeDecodeError:
                continue
            self.buffer = self.buffer[cut:]
            return text
        return ""

    def flush(self) -> str:
        text, self.buffer = self.buffer.decode("utf-8", errors="replace"), b""
        return text
