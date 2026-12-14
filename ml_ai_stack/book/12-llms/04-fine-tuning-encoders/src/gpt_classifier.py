"""A decoder-only GPT (chapter 12.7) used as a text classifier, chapter 12.4 Step 11.

Under the causal mask, only the last real token has attended to the whole input, so a classification
head must read the hidden state at that position. Padding makes "the last real token" depend on the
sentence: with right padding it sits at index (length - 1), not at index -1.
"""
from __future__ import annotations

import sys
from pathlib import Path

_GPT_SRC = Path(__file__).resolve().parents[2] / "07-gpt-from-scratch" / "src"
if str(_GPT_SRC) not in sys.path:
    sys.path.append(str(_GPT_SRC))
_BERT_SRC = Path(__file__).resolve().parents[2] / "03-encoder-models-bert" / "src"
if str(_BERT_SRC) not in sys.path:
    sys.path.append(str(_BERT_SRC))

import copy  # noqa: E402

import torch  # noqa: E402
from torch import nn  # noqa: E402

from gpt_scratch import GPT, GPTConfig  # noqa: E402,F401

GPT_POOLS = ("last", "first", "mean", "last_unsafe")
GPT_MODES = ("head", "last", "all")


def lengths_from_padding(ids: torch.Tensor, pad_id: int) -> torch.Tensor:
    """Number of real (non-pad) tokens in each right-padded row."""
    return (ids != pad_id).sum(dim=1)


def pretrain_causal_lm(model: GPT, ids: torch.Tensor, pad_id: int, steps: int = 400, batch: int = 64,
                       lr: float = 3e-3, seed: int = 0) -> list[float]:
    """Next-token pretraining on right-padded sentences; padded targets are ignored. Returns the loss per step."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    model.train()
    losses = []
    for _ in range(steps):
        x = ids[torch.randint(0, len(ids), (batch,), generator=g)]
        logits, _ = model(x[:, :-1])
        loss = nn.functional.cross_entropy(logits.flatten(0, 1), x[:, 1:].flatten(), ignore_index=pad_id)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
    return losses


class GPTClassifier(nn.Module):
    """GPT trunk + pooled hidden state + dropout + a new Linear(d, K) head (the vocabulary head is dropped).

    pool="last"        hidden state at the last real token (index length-1): the correct recipe
    pool="first"       hidden state at position 0, which can only see itself (a useless baseline)
    pool="mean"        mean over real tokens
    pool="last_unsafe" hidden state at index -1, correct only if no row is padded (the classic bug)
    """

    def __init__(self, gpt: GPT, n_classes: int, pad_id: int, pool: str = "last", dropout: float = 0.1):
        super().__init__()
        if pool not in GPT_POOLS:
            raise ValueError(f"pool must be one of {GPT_POOLS}")
        self.gpt, self.pool, self.pad_id = gpt, pool, pad_id
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(gpt.cfg.d_model, n_classes)
        nn.init.normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def pooled(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.gpt.features(ids)                                   # (B, T, d)
        lengths = lengths_from_padding(ids, self.pad_id)
        if self.pool == "last":
            return h[torch.arange(len(ids)), lengths - 1]
        if self.pool == "first":
            return h[:, 0]
        if self.pool == "last_unsafe":
            return h[:, -1]
        mask = (ids != self.pad_id).unsqueeze(-1).to(h.dtype)
        return (h * mask).sum(1) / mask.sum(1)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.head(self.drop(self.pooled(ids)))


def gpt_classifier(pretrained: GPT | None, cfg: GPTConfig, n_classes: int, pad_id: int, pool: str = "last",
                   seed: int = 0) -> GPTClassifier:
    """A fresh classifier around a deep copy of `pretrained` (None: a randomly initialised GPT)."""
    torch.manual_seed(seed)
    gpt = copy.deepcopy(pretrained) if pretrained is not None else GPT(cfg)
    return GPTClassifier(gpt, n_classes, pad_id, pool)


def set_gpt_trainable(model: GPTClassifier, mode: str) -> None:
    """head: only the new head. last: head + the last block + final LayerNorm. all: everything."""
    if mode not in GPT_MODES:
        raise ValueError(f"mode must be one of {GPT_MODES}")
    for p in model.parameters():
        p.requires_grad = mode == "all"
    for p in model.head.parameters():
        p.requires_grad = True
    if mode == "last":
        for p in list(model.gpt.blocks)[-1].parameters():
            p.requires_grad = True
        for p in model.gpt.ln_f.parameters():
            p.requires_grad = True


def fit_gpt_classifier(model: GPTClassifier, ids: torch.Tensor, y: torch.Tensor, epochs: int = 20, batch: int = 16,
                       lr_head: float = 1e-2, lr_trunk: float = 1e-3, weight_decay: float = 0.01,
                       seed: int = 0) -> list[float]:
    """AdamW over the parameters that require gradients, with a separate learning rate for the trunk."""
    g = torch.Generator().manual_seed(seed)
    trunk = [p for p in model.gpt.parameters() if p.requires_grad]
    groups = [{"params": list(model.head.parameters()), "lr": lr_head}]
    if trunk:
        groups.append({"params": trunk, "lr": lr_trunk})
    opt = torch.optim.AdamW(groups, weight_decay=weight_decay)
    history = []
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(ids), generator=g)
        total = 0.0
        for i in range(0, len(ids), batch):
            idx = perm[i:i + batch]
            loss = nn.functional.cross_entropy(model(ids[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        history.append(total / len(ids))
    return history


@torch.no_grad()
def classify(model: GPTClassifier, vocab, words: list[str], max_len: int, labels: list[str]) -> str:
    """Encode (truncating to max_len), pad on the right, read the last real token, return the label name."""
    model.eval()
    ids = torch.tensor([vocab.encode(words, max_len)])
    return labels[model(ids).argmax(-1).item()]


@torch.no_grad()
def _accuracy(model: nn.Module, ids: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()
    return (model(ids).argmax(-1) == y).float().mean().item()


@torch.no_grad()
def accuracy_one_by_one(model: nn.Module, ids: torch.Tensor, y: torch.Tensor, pad_id: int) -> float:
    """Accuracy when every sentence is run alone with its padding removed, as a deployed `classify` would."""
    model.eval()
    hits = 0
    for row, label in zip(ids, y):
        n = int((row != pad_id).sum())
        hits += int(model(row[None, :n]).argmax(-1).item() == label.item())
    return hits / len(ids)


def run_gpt_experiment(pretrained: GPT | None, cfg: GPTConfig, vocab, pool: str, mode: str, n_train: int = 16,
                       lr_trunk: float = 1e-3, epochs: int = 20, seed: int = 0, n_val: int = 400) -> dict[str, float]:
    """Fine-tune on n_train sentences with side-a words; report accuracy on train sentences and on fresh
    sentences made of the unseen side-b synonyms (in padded batches and, as "alone", one sentence at a time
    without padding), plus the number of trainable parameters."""
    from encoder_finetune import TOPIC_NAMES, make_task
    trx, try_, unseen_x, unseen_y = make_task(n_train, n_val, vocab, max_len=cfg.context_length, seed=seed, val_side="b")
    model = gpt_classifier(pretrained, cfg, len(TOPIC_NAMES), vocab.pad, pool, seed=seed)
    set_gpt_trainable(model, mode)
    fit_gpt_classifier(model, trx, try_, epochs=epochs, lr_trunk=lr_trunk, seed=seed)
    return {"trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "train": _accuracy(model, trx, try_), "unseen": _accuracy(model, unseen_x, unseen_y),
            "alone": accuracy_one_by_one(model, unseen_x, unseen_y, vocab.pad)}
