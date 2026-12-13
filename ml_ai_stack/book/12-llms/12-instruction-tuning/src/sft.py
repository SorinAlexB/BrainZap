"""Supervised fine-tuning (SFT) on a synthetic instruction dataset (chapter 12.12).

Each example is (task, input, output). The prompt is the task and input in a
fixed template; the model must produce the output followed by an end token.
Labels for prompt and padding positions are IGNORE (-100), the value PyTorch's
cross_entropy skips by default, so only response tokens are trained.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import torch
import torch.nn.functional as F

IGNORE = -100
PAD, EOS = 0, 1
LETTERS = "abcdefgh"

TASKS = {
    "reverse": lambda s: s[::-1],
    "upper": lambda s: s.upper(),
    "sort": lambda s: "".join(sorted(s)),
    "first": lambda s: s[0],
}


class SFTTokenizer:
    """Characters plus two special tokens: <pad> (id 0) and <eos> (id 1)."""

    def __init__(self):
        alphabet = sorted(set("abcdefghijklmnopqrstuvwxyz" + LETTERS.upper() + ":\n "))
        self.itos = ["<pad>", "<eos>"] + alphabet
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, s: str) -> list[int]:
        return [self.stoi[c] for c in s]

    def decode(self, ids) -> str:
        """Text of the ids, stopping at the first <eos> and skipping <pad>."""
        out = []
        for i in ids:
            i = int(i)
            if i == EOS:
                break
            if i != PAD:
                out.append(self.itos[i])
        return "".join(out)


@dataclass
class Example:
    task: str
    input: str
    output: str


def make_dataset(n: int, seed: int, min_len: int = 3, max_len: int = 6) -> list[Example]:
    """n random examples: a task and a random string of letters a-h."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        task = rng.choice(sorted(TASKS))
        s = "".join(rng.choice(LETTERS) for _ in range(rng.randint(min_len, max_len)))
        out.append(Example(task, s, TASKS[task](s)))
    return out


def make_splits(n_train: int, n_test: int, seed: int = 0) -> tuple[list[Example], list[Example]]:
    """Train and test sets with no (task, input) pair in common."""
    test = make_dataset(n_test, seed + 1)
    seen = {(e.task, e.input) for e in test}
    train: list[Example] = []
    k = 0
    while len(train) < n_train:
        for e in make_dataset(n_train, seed + 1000 + k):
            if (e.task, e.input) not in seen and len(train) < n_train:
                train.append(e)
        k += 1
    return train, test


def format_prompt(ex: Example) -> str:
    """The instruction template. The model sees this and must continue with the output."""
    return f"task: {ex.task}\ninput: {ex.input}\noutput: "


def build_example(tok: SFTTokenizer, ex: Example, mask_prompt: bool = True) -> tuple[list[int], list[int]]:
    """Input ids and next-token labels for one example.

    The full sequence is prompt + output + <eos>. Inputs are all tokens but the
    last, labels are all tokens but the first (the usual one-step shift). With
    mask_prompt, the labels whose target is a prompt token become IGNORE: the
    first trained label is the first output token, predicted from the whole prompt.
    """
    prompt = tok.encode(format_prompt(ex))
    response = tok.encode(ex.output) + [EOS]
    ids = prompt + response
    inputs, labels = ids[:-1], ids[1:]
    if mask_prompt:
        labels = [IGNORE] * (len(prompt) - 1) + labels[len(prompt) - 1:]
    return inputs, labels


def collate(batch: list[tuple[list[int], list[int]]], pad_id: int = PAD, ignore_index: int = IGNORE,
            max_length: int | None = None, mask_label_ids: tuple[int, ...] = ()) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad to the longest example: inputs with `pad_id`, labels with `ignore_index`.

    max_length: truncate every row (inputs and labels) to this many positions first, which can cut off a
    response and its <eos>. mask_label_ids: label ids that are always ignored; passing the pad id when it
    equals <eos> is the classic bug, because the <eos> that ends a response is then ignored as well.
    Usable as DataLoader(collate_fn=functools.partial(collate, pad_id=EOS)).
    """
    if max_length is not None:
        batch = [(x[:max_length], y[:max_length]) for x, y in batch]
    T = max(len(x) for x, _ in batch)
    X = torch.full((len(batch), T), pad_id, dtype=torch.long)
    Y = torch.full((len(batch), T), ignore_index, dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        X[i, :len(x)] = torch.tensor(x)
        Y[i, :len(y)] = torch.tensor(y)
    for tid in mask_label_ids:
        Y[Y == tid] = ignore_index
    return X, Y


def count_truncated_eos(batch: list[tuple[list[int], list[int]]], max_length: int) -> int:
    """How many examples lose their end-of-sequence label when cut to max_length positions."""
    return sum(EOS in y and EOS not in y[:max_length] for _, y in batch)


def pad_tokens(lengths: list[int], batch_size: int, strategy: str = "batch") -> int:
    """Padding tokens computed for a list of example lengths.

    "global": every row padded to the longest example of the whole dataset.
    "batch": consecutive batches, each padded to its own longest row (dynamic padding).
    "sorted": like "batch" after sorting by length (bucketing), which minimises the padding."""
    if strategy == "global":
        top = max(lengths)
        return sum(top - n for n in lengths)
    if strategy not in ("batch", "sorted"):
        raise ValueError("strategy must be 'global', 'batch' or 'sorted'")
    ls = sorted(lengths) if strategy == "sorted" else list(lengths)
    total = 0
    for i in range(0, len(ls), batch_size):
        chunk = ls[i:i + batch_size]
        total += sum(max(chunk) - n for n in chunk)
    return total


def masked_lm_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Mean cross-entropy over positions whose label is not IGNORE."""
    return F.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=IGNORE)


def train_sft(model, tok: SFTTokenizer, data: list[Example], steps: int, batch_size: int = 32,
              lr: float = 3e-3, mask_prompt: bool = True, seed: int = 0, collate_fn=None) -> list[float]:
    """SFT with AdamW on random mini-batches. Returns the loss at every step.

    collate_fn builds (inputs, labels) from a list of built examples; the default pads with <pad>."""
    collate_fn = collate_fn or collate
    rng = random.Random(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    losses = []
    for _ in range(steps):
        X, Y = collate_fn([build_example(tok, rng.choice(data), mask_prompt) for _ in range(batch_size)])
        loss = masked_lm_loss(model(X), Y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    model.eval()
    return losses


@torch.no_grad()
def respond(model, tok: SFTTokenizer, ex: Example, max_new: int = 10) -> str:
    """Greedy-decode the model's answer to ex's prompt, stopping at <eos>."""
    ids = tok.encode(format_prompt(ex))
    start = len(ids)
    for _ in range(max_new):
        nxt = int(model(torch.tensor([ids]))[0, -1].argmax())
        ids.append(nxt)
        if nxt == EOS:
            break
    return tok.decode(ids[start:])


def exact_match_by_task(model, tok: SFTTokenizer, data: list[Example]) -> dict[str, float]:
    """Fraction of examples answered exactly right, per task."""
    hits: dict[str, list[bool]] = {}
    for ex in data:
        hits.setdefault(ex.task, []).append(respond(model, tok, ex) == ex.output)
    return {t: sum(v) / len(v) for t, v in sorted(hits.items())}


@torch.no_grad()
def stops_within_budget(model, tok: SFTTokenizer, data: list[Example], max_new: int = 10) -> float:
    """Fraction of test prompts for which greedy decoding emits <eos> within max_new new tokens."""
    stopped = 0
    for ex in data:
        ids = tok.encode(format_prompt(ex))
        for _ in range(max_new):
            nxt = int(model(torch.tensor([ids]))[0, -1].argmax())
            ids.append(nxt)
            if nxt == EOS:
                stopped += 1
                break
    return stopped / len(data)
