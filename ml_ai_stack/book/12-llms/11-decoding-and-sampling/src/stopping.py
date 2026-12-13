"""Stopping conditions for autoregressive decoding (chapter 12.11, Step 7)."""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

StepFn = Callable[[Sequence[int]], np.ndarray]


def generate(step_fn: StepFn, token_text: Callable[[int], str], prefix: Sequence[int], max_new_tokens: int,
             stop_sequences: Sequence[str] = (), eos_id: int | None = None) -> tuple[str, str]:
    """Greedy-decode until a stop condition fires. Returns (text, reason).

    reason is "stop_sequence", "eos" or "max_tokens". The text excludes the stop sequence and
    everything after it, and a stop sequence may span several tokens. The end-of-sequence token
    is never part of the text.
    """
    seq = list(prefix)
    text = ""
    for _ in range(max_new_tokens):
        nxt = int(np.argmax(step_fn(seq)))
        if nxt == eos_id:
            return text, "eos"
        seq.append(nxt)
        text += token_text(nxt)
        hits = [text.find(s) for s in stop_sequences if s and s in text]
        if hits:
            return text[:min(hits)], "stop_sequence"
    return text, "max_tokens"


class ScriptedModel:
    """A fake character model that writes `target` and then emits end-of-sequence.

    The next token depends only on how many tokens were generated so far, so the output is exact
    and the effect of a stopping rule is not mixed with model errors.
    """

    def __init__(self, target: str) -> None:
        self.target = target
        self.chars = sorted(set(target))
        self.eos_id = len(self.chars)
        self.prefix_len = 0

    def encode(self, s: str) -> list[int]:
        return [self.chars.index(c) for c in s]

    def token_text(self, i: int) -> str:
        return self.chars[i]

    def step(self, seq: Sequence[int]) -> np.ndarray:
        k = len(seq) - self.prefix_len
        logits = np.full(len(self.chars) + 1, -50.0)
        logits[self.eos_id if k >= len(self.target) else self.chars.index(self.target[k])] = 0.0
        return logits


def json_reply_ok(text: str, required: Sequence[str]) -> bool:
    """True when text parses as a JSON object that has every required key (the check of chapter 13.2)."""
    import json
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return False
    return isinstance(obj, dict) and all(k in obj for k in required)
