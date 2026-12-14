"""Tokenizer design choices from chapter 12.2: pre-tokenizers, special tokens, a lossy WordPiece-like encoder.

Three byte-level BPE variants differ only in the pre-tokenizer (the rule that
decides where merges may not cross). A fourth, uncased and lossy encoder shows
what older vocabulary-based tokenizers throw away.
"""
from __future__ import annotations

import re
from collections import Counter

from bpe_tokenizer import SPLIT_PATTERN, ByteBPE, pretokenize

# (b) code-aware: a run of two or more spaces or tabs stays one chunk, so
# indentation can become a single token. Everything else is the baseline rule.
CODE_PATTERN = re.compile(r"\n+|[ \t]{2,}|\t|" + SPLIT_PATTERN.pattern)
# (c) digit-splitting: every digit is its own chunk, so "870" is always 3 pieces.
DIGIT_PATTERN = re.compile(r"\d|" + SPLIT_PATTERN.pattern.replace(" ?\\d+|", ""))


def code_pretokenize(text: str) -> list[str]:
    """Baseline split, but runs of spaces/tabs form one chunk."""
    return CODE_PATTERN.findall(text)


def digit_pretokenize(text: str) -> list[str]:
    """Baseline split, but every digit is a chunk of its own."""
    return DIGIT_PATTERN.findall(text)


def synthetic_code(n_functions: int = 60) -> str:
    """Deterministic Python-like source with 4-space and tab indentation and many numbers."""
    parts = []
    for i in range(n_functions):
        indent = "\t" if i % 3 == 0 else "    "
        parts.append(
            f"def f{i}(x):\n{indent}if x > {i * 7 % 100}:\n{indent}{indent}return x * {i + 10}.0 + {i * 13 % 1000}\n"
            f"{indent}total = {i * 31 % 997} + {i} * 50 + 1000\n{indent}return total\n\n"
        )
    return "".join(parts)


class LossyWordPiece:
    """A toy uncased WordPiece-style encoder: lowercases, drops newlines and spacing, marks
    characters outside its vocabulary as [UNK]. Word pieces after the first carry a '##' prefix."""

    UNK = "[UNK]"

    def __init__(self, text: str, n_words: int = 500) -> None:
        words = re.findall(r"\w+|[^\w\s]", text.lower())
        counts = Counter(words)
        self.chars = {c for w in counts for c in w}
        self.words = {w for w, _ in counts.most_common(n_words)}

    def tokenize(self, text: str) -> list[str]:
        out: list[str] = []
        for word in re.findall(r"\w+|[^\w\s]", text.lower()):
            if word in self.words:
                out.append(word)
                continue
            i = 0
            while i < len(word):  # greedy longest known piece starting at i; an unknown character is [UNK]
                j = next((j for j in range(len(word), i, -1)
                          if word[i:j] in self.words or (j == i + 1 and word[i] in self.chars)), None)
                piece = word[i:j] if j else self.UNK
                out.append(piece if i == 0 or piece == self.UNK else "##" + piece)
                i = j or i + 1
        return out


def tokens_per_segment(tokenizers: dict[str, object], segments: list[str]) -> dict[str, list[int]]:
    """Token count of every segment under every tokenizer (BPE objects or LossyWordPiece)."""
    out = {}
    for name, t in tokenizers.items():
        out[name] = [len(t.tokenize(s)) if isinstance(t, LossyWordPiece) else len(t.encode(s)) for s in segments]
    return out


def train_variants(text: str, vocab_size: int, special: list[str]) -> dict[str, ByteBPE]:
    """Train the baseline, code-aware and digit-splitting BPE on the same text."""
    return {
        "baseline": ByteBPE(pretokenize).train(text, vocab_size, special),
        "code-aware": ByteBPE(code_pretokenize).train(text, vocab_size, special),
        "digits": ByteBPE(digit_pretokenize).train(text, vocab_size, special),
    }
