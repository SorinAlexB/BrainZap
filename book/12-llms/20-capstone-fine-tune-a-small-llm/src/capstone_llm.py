"""Capstone 12.20: pretrain a tiny GPT, fine-tune it on templated instructions, evaluate before and after.

Everything needed is in this one file: a character tokenizer, a small GPT, a
LoRA layer, a synthetic instruction task with a held-out split, SFT with
prompt masking, greedy decoding and the evaluation metrics.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

IGNORE = -100
PAD, EOS = 0, 1

# ---------------------------------------------------------------- tokenizer


class Tokenizer:
    """Characters plus <pad> (id 0) and <eos> (id 1)."""

    def __init__(self, text: str):
        self.itos = ["<pad>", "<eos>"] + sorted(set(text))
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, s: str) -> list[int]:
        return [self.stoi[c] for c in s]

    def decode(self, ids) -> str:
        """Text up to the first <eos>, skipping <pad>."""
        out = []
        for i in ids:
            i = int(i)
            if i == EOS:
                break
            if i != PAD:
                out.append(self.itos[i])
        return "".join(out)


# ---------------------------------------------------------------- model


@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int = 48
    n_layer: int = 2
    n_head: int = 4
    d_model: int = 64


class Attention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size, dtype=torch.bool))
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        att = (q @ k.transpose(-2, -1)) / math.sqrt(C // self.n_head)
        att = att.masked_fill(~self.mask[:T, :T], float("-inf")).softmax(dim=-1)
        return self.proj((att @ v).transpose(1, 2).reshape(B, T, C))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(cfg.d_model), nn.LayerNorm(cfg.d_model)
        self.attn = Attention(cfg)
        self.fc1 = nn.Linear(cfg.d_model, 4 * cfg.d_model)
        self.fc2 = nn.Linear(4 * cfg.d_model, cfg.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class TinyGPT(nn.Module):
    """Pre-norm decoder-only Transformer with learned positions. forward: (B, T) ids -> (B, T, vocab) logits."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(idx.shape[1]))
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln_f(x))


# ---------------------------------------------------------------- LoRA


class LoRALinear(nn.Module):
    """y = base(x) + (alpha / r) * x A^T B^T with the base frozen and B = 0 at the start."""

    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        self.scaling = alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scaling


def add_lora(model: nn.Module, r: int, alpha: float, targets=("qkv", "proj", "fc1", "fc2")) -> nn.Module:
    """Freeze all weights, then wrap every nn.Linear whose attribute name is in targets."""
    for p in model.parameters():
        p.requires_grad_(False)
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and name in targets:
                setattr(module, name, LoRALinear(child, r, alpha))
    return model


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


# ---------------------------------------------------------------- pretraining on raw text


def get_batch(data: torch.Tensor, block_size: int, batch_size: int, gen: torch.Generator):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,), generator=gen)
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x, y


def pretrain(model: TinyGPT, data: torch.Tensor, steps: int, batch_size: int = 32,
             lr: float = 3e-3, seed: int = 0) -> list[float]:
    """Next-token cross-entropy on contiguous windows of raw text."""
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    losses = []
    model.train()
    for _ in range(steps):
        x, y = get_batch(data, model.cfg.block_size, batch_size, gen)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    model.eval()
    return losses


@torch.no_grad()
def text_loss(model: TinyGPT, data: torch.Tensor, n_batches: int = 10, batch_size: int = 32) -> float:
    """Mean next-token loss on fixed random windows (seed 0): the 'old skill' meter."""
    gen = torch.Generator().manual_seed(0)
    total = 0.0
    for _ in range(n_batches):
        x, y = get_batch(data, model.cfg.block_size, batch_size, gen)
        total += F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()
    return total / n_batches


# ---------------------------------------------------------------- the instruction task

TASKS = {
    "last": lambda s: s[-1],                                  # copy one character
    "reverse": lambda s: s[::-1],                             # copy all, in reverse order
    "max": lambda s: max(s),                                  # largest digit (compare)
    "even": lambda s: "yes" if int(s[-1]) % 2 == 0 else "no",  # classification
}
TASK_CHARS = "0123456789 :\n" + "".join(sorted(set("".join(TASKS) + "taskinputoutputyesno")))


@dataclass(frozen=True)
class Example:
    task: str
    text: str            # a string of digits

    @property
    def output(self) -> str:
        return TASKS[self.task](self.text)

    @property
    def prompt(self) -> str:
        return f"task: {self.task}\ninput: {self.text}\noutput: "


def make_splits(n_train: int, n_test: int, seed: int = 0) -> tuple[list[Example], list[Example]]:
    """Random (task, digit string of length 3 to 5) examples; no test pair appears in the training set.

    A test score therefore measures the rule the model learned, not memory of seen inputs.
    """
    rng = random.Random(seed)

    def draw() -> Example:
        task = rng.choice(sorted(TASKS))
        return Example(task, "".join(rng.choice("0123456789") for _ in range(rng.randint(3, 5))))

    test = {draw() for _ in range(n_test)}
    while len(test) < n_test:
        test.add(draw())
    train: list[Example] = []
    while len(train) < n_train:
        ex = draw()
        if ex not in test:
            train.append(ex)
    return train, sorted(test, key=lambda e: (e.task, e.text))


STATEMENTS = {
    "last": lambda t: f"the last digit of {t} is {t[-1]}.",
    "reverse": lambda t: f"{t} reversed is {t[::-1]}.",
    "max": lambda t: f"the largest digit of {t} is {max(t)}.",
    "even": lambda t: f"is {t} even? {'yes' if int(t[-1]) % 2 == 0 else 'no'}.",
}


def make_pretrain_text(n: int, exclude: set[str], seed: int = 0) -> str:
    """n plain-text statements of the same four facts, in a different format than the instructions.

    This stands in for web text that happens to contain the skill. Digit strings in `exclude` (the
    test inputs) never appear: the decontamination step that keeps the held-out score honest.
    """
    rng = random.Random(seed)
    lines = []
    while len(lines) < n:
        t = "".join(rng.choice("0123456789") for _ in range(rng.randint(3, 5)))
        if t not in exclude:
            lines.append(STATEMENTS[rng.choice(sorted(STATEMENTS))](t))
    return "\n".join(lines) + "\n"


def build_example(tok: Tokenizer, ex: Example) -> tuple[list[int], list[int]]:
    """Inputs and shifted labels for prompt + output + <eos>; prompt labels are IGNORE."""
    prompt = tok.encode(ex.prompt)
    ids = prompt + tok.encode(ex.output) + [EOS]
    labels = ids[1:]
    labels = [IGNORE] * (len(prompt) - 1) + labels[len(prompt) - 1:]
    return ids[:-1], labels


def collate(batch):
    T = max(len(x) for x, _ in batch)
    X = torch.full((len(batch), T), PAD, dtype=torch.long)
    Y = torch.full((len(batch), T), IGNORE, dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        X[i, :len(x)] = torch.tensor(x)
        Y[i, :len(y)] = torch.tensor(y)
    return X, Y


def response_loss(model: nn.Module, tok: Tokenizer, data: list[Example]) -> float:
    """Mean cross-entropy over the response tokens (answer digits and <eos>) of data."""
    with torch.no_grad():
        X, Y = collate([build_example(tok, ex) for ex in data])
        return F.cross_entropy(model(X).flatten(0, 1), Y.flatten(), ignore_index=IGNORE).item()


def finetune(model: nn.Module, tok: Tokenizer, data: list[Example], steps: int, batch_size: int = 32,
             lr: float = 3e-3, seed: int = 0) -> list[float]:
    """SFT: AdamW on the trainable parameters only, loss on response tokens only."""
    rng = random.Random(seed)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    model.train()
    losses = []
    for _ in range(steps):
        X, Y = collate([build_example(tok, rng.choice(data)) for _ in range(batch_size)])
        loss = F.cross_entropy(model(X).flatten(0, 1), Y.flatten(), ignore_index=IGNORE)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    model.eval()
    return losses


@torch.no_grad()
def respond_all(model: nn.Module, tok: Tokenizer, data: list[Example], max_new: int = 4) -> list[str]:
    """Greedy answers for every example. Prompts of equal length are decoded as one batch."""
    out = [""] * len(data)
    groups: dict[int, list[int]] = {}
    for i, ex in enumerate(data):
        groups.setdefault(len(ex.prompt), []).append(i)
    for idxs in groups.values():
        ids = torch.tensor([tok.encode(data[i].prompt) for i in idxs])
        start = ids.shape[1]
        for _ in range(max_new):
            nxt = model(ids)[:, -1].argmax(dim=-1, keepdim=True)
            ids = torch.cat([ids, nxt], dim=1)
        for row, i in zip(ids, idxs):
            out[i] = tok.decode(row[start:])
    return out


def exact_match(model: nn.Module, tok: Tokenizer, data: list[Example]) -> dict[str, float]:
    """Fraction answered exactly right, per task and overall ('all')."""
    answers = respond_all(model, tok, data)
    hits: dict[str, list[bool]] = {}
    for ex, ans in zip(data, answers):
        hits.setdefault(ex.task, []).append(ans == ex.output)
    res = {t: sum(v) / len(v) for t, v in sorted(hits.items())}
    res["all"] = sum(sum(v) for v in hits.values()) / len(data)
    return res
