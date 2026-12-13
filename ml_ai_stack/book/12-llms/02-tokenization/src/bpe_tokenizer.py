"""Byte-level byte-pair encoding (BPE) from chapter 12.2.

Training learns an ordered list of merges over UTF-8 bytes; encoding applies
them by rank; decoding concatenates bytes. Every string round-trips, because
every string is a sequence of bytes and the 256 single bytes are always in the
vocabulary.
"""
from __future__ import annotations

import re
from collections import Counter

# An approximation of GPT-2's pre-tokenization pattern using only the standard
# `re` module: contractions, optional space + letters, optional space + digits,
# optional space + other symbols, then whitespace. [^\W\d_] means "a letter".
SPLIT_PATTERN = re.compile(
    r"""'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+"""
)


def pretokenize(text: str) -> list[str]:
    """Split text into chunks that merges may not cross. Chunks concatenate back to text."""
    return SPLIT_PATTERN.findall(text)


def pair_counts(chunks: dict[tuple[int, ...], int]) -> Counter:
    """Count adjacent id pairs over chunk types, weighted by how often each chunk occurs."""
    counts: Counter = Counter()
    for ids, freq in chunks.items():
        for pair in zip(ids, ids[1:]):
            counts[pair] += freq
    return counts


def merge(ids: tuple[int, ...] | list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every non-overlapping occurrence of `pair` (left to right) by `new_id`."""
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class ByteBPE:
    """A byte-level BPE tokenizer with optional special tokens."""

    def __init__(self, pretokenizer=None) -> None:
        # the splitter that decides where merges may not cross (default: GPT-2-like)
        self.pretokenizer = pretokenizer or pretokenize
        self.merges: dict[tuple[int, int], int] = {}  # pair -> new id; insertion order = rank
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.special: dict[str, int] = {}
        self._cache: dict[str, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab) + len(self.special)

    def train(self, text: str, vocab_size: int, special_tokens: list[str] | None = None) -> "ByteBPE":
        """Learn vocab_size - 256 - len(special_tokens) merges from text."""
        special_tokens = special_tokens or []
        n_merges = vocab_size - 256 - len(special_tokens)
        if n_merges < 0:
            raise ValueError("vocab_size must be at least 256 + number of special tokens")
        self.__init__(self.pretokenizer)
        chunks = Counter(tuple(c.encode("utf-8")) for c in self.pretokenizer(text))
        for i in range(n_merges):
            counts = pair_counts(chunks)
            if not counts:
                break  # every chunk is a single token: nothing left to merge
            # most frequent pair; ties go to the smallest pair of ids, so training is deterministic
            best = max(counts, key=lambda p: (counts[p], -p[0], -p[1]))
            new_id = 256 + i
            self.merges[best] = new_id
            self.vocab[new_id] = self.vocab[best[0]] + self.vocab[best[1]]
            chunks = Counter({tuple(merge(ids, best, new_id)) if best[0] in ids else ids: f
                              for ids, f in chunks.items()})
        for j, tok in enumerate(special_tokens):
            self.special[tok] = len(self.vocab) + j
        return self

    def _encode_chunk(self, chunk: str) -> list[int]:
        if chunk in self._cache:
            return self._cache[chunk]
        ids = list(chunk.encode("utf-8"))
        while len(ids) >= 2:
            # the adjacent pair that was learned earliest (lowest new id) is merged first
            pair = min(zip(ids, ids[1:]), key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = merge(ids, pair, self.merges[pair])
        self._cache[chunk] = ids
        return ids

    def encode(self, text: str, allow_special: bool = True) -> list[int]:
        """Text to token ids. Special tokens are recognised only if allow_special."""
        if not self.special or not allow_special:
            parts = [text]
        else:
            pat = "(" + "|".join(re.escape(s) for s in sorted(self.special, key=len, reverse=True)) + ")"
            parts = re.split(pat, text)
        out: list[int] = []
        for part in parts:
            if allow_special and part in self.special:
                out.append(self.special[part])
            else:
                for chunk in self.pretokenizer(part):
                    out.extend(self._encode_chunk(chunk))
        return out

    def decode(self, ids: list[int]) -> str:
        """Token ids to text. Invalid UTF-8 (a sequence cut mid-character) becomes U+FFFD."""
        inverse_special = {i: s.encode("utf-8") for s, i in self.special.items()}
        data = b"".join(inverse_special[i] if i in inverse_special else self.vocab[i] for i in ids)
        return data.decode("utf-8", errors="replace")

    def token_strings(self, ids: list[int]) -> list[str]:
        """Human-readable pieces, one per id (partial UTF-8 shown as U+FFFD)."""
        return [self.decode([i]) for i in ids]
