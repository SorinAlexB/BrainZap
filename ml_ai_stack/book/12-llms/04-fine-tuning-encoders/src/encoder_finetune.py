"""Fine-tuning a pretrained encoder for classification, chapter 12.4.

Reuses the tiny BERT-style encoder and the synthetic topic language of chapter 12.3.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Chapter 12.3 owns the encoder and the toy language; put its src/ on the import path.
_BERT_SRC = Path(__file__).resolve().parents[2] / "03-encoder-models-bert" / "src"
if str(_BERT_SRC) not in sys.path:
    sys.path.append(str(_BERT_SRC))

import copy  # noqa: E402

import torch  # noqa: E402
from torch import nn  # noqa: E402

from bert_mini import BertConfig, Encoder, MaskedLM, mean_pool, train_mlm  # noqa: E402,F401
from toy_topics import TOPIC_NAMES, WordVocab, corpus  # noqa: E402,F401

MODES = ("head", "top1", "top2", "all")


class SequenceClassifier(nn.Module):
    """Encoder + pooled vector + dropout + one linear layer producing class logits.

    pool="cls" uses the final vector of [CLS] (position 0); pool="mean" averages
    the vectors of all non-padding tokens.
    """

    def __init__(self, encoder: Encoder, n_classes: int, pool: str = "cls", dropout: float = 0.1):
        super().__init__()
        if pool not in ("cls", "mean"):
            raise ValueError("pool must be 'cls' or 'mean'")
        self.encoder, self.pool = encoder, pool
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(encoder.cfg.d_model, n_classes)
        nn.init.normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def pooled(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.encoder(ids)
        return h[:, 0] if self.pool == "cls" else mean_pool(h, ids, self.encoder.pad_id)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.head(self.drop(self.pooled(ids)))


def set_trainable(model: SequenceClassifier, mode: str) -> None:
    """Choose which parameters receive gradients.

    head: only the linear head (frozen features). top1 / top2: head plus the last
    one / two encoder blocks and the final LayerNorm. all: everything (full fine-tuning).
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    for p in model.parameters():
        p.requires_grad = mode == "all"
    for p in model.head.parameters():
        p.requires_grad = True
    k = {"top1": 1, "top2": 2}.get(mode, 0)
    if k:
        for blk in list(model.encoder.blocks)[-k:]:
            for p in blk.parameters():
                p.requires_grad = True
        for p in model.encoder.ln.parameters():
            p.requires_grad = True


def count_params(model: nn.Module) -> tuple[int, int]:
    """(trainable, total) parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


def make_task(n_train: int, n_val: int, vocab: WordVocab, max_len: int = 12, seed: int = 0,
              train_side: str | None = "a", val_side: str | None = "b"):
    """Topic-classification data. Training sentences use only one side of every synonym pair,
    validation sentences only the other side, so a classifier cannot succeed by memorising words.

    Returns (train_ids, train_y, val_ids, val_y) as tensors.
    """
    tr, ytr = corpus(n_train, seed=seed, side=train_side)
    va, yva = corpus(n_val, seed=seed + 1000, side=val_side)
    enc = lambda ss: torch.tensor([vocab.encode(s, max_len) for s in ss])  # noqa: E731
    return enc(tr), torch.tensor(ytr), enc(va), torch.tensor(yva)


@torch.no_grad()
def accuracy(model: nn.Module, ids: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()
    return (model(ids).argmax(-1) == y).float().mean().item()


def fit(model: SequenceClassifier, ids: torch.Tensor, y: torch.Tensor, epochs: int = 30, batch: int = 16,
        lr_head: float = 1e-2, lr_encoder: float = 1e-3, weight_decay: float = 0.01, seed: int = 0) -> list[float]:
    """Train with AdamW. Only parameters with requires_grad=True are given to the optimizer;
    encoder and head can use different learning rates. Returns the mean loss of each epoch.
    """
    g = torch.Generator().manual_seed(seed)
    enc = [p for p in model.encoder.parameters() if p.requires_grad]
    groups = [{"params": list(model.head.parameters()), "lr": lr_head}]
    if enc:
        groups.append({"params": enc, "lr": lr_encoder})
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
def extract_features(encoder: Encoder, ids: torch.Tensor, pool: str = "mean") -> torch.Tensor:
    """Pooled encoder output with the encoder in eval mode (no gradient)."""
    encoder.eval()
    h = encoder(ids)
    return h[:, 0] if pool == "cls" else mean_pool(h, ids, encoder.pad_id)


def clone_classifier(pretrained: Encoder | None, cfg: BertConfig, n_classes: int, pool: str = "cls",
                     seed: int = 0, pad_id: int = 0) -> SequenceClassifier:
    """A fresh classifier. pretrained=None gives a randomly initialised encoder (train from scratch)."""
    torch.manual_seed(seed)
    enc = copy.deepcopy(pretrained) if pretrained is not None else Encoder(cfg, pad_id)
    return SequenceClassifier(enc, n_classes, pool)


def weight_drift(model: SequenceClassifier, pretrained: Encoder) -> float:
    """Relative distance the encoder has moved from its pretrained weights: ||w - w0|| / ||w0||."""
    new = torch.cat([p.detach().flatten() for p in model.encoder.parameters()])
    old = torch.cat([p.detach().flatten() for p in pretrained.parameters()])
    return ((new - old).norm() / old.norm()).item()


def run_experiment(pretrained: Encoder | None, cfg: BertConfig, vocab: WordVocab, mode: str, n_train: int,
                   pool: str = "mean", lr_encoder: float = 1e-3, epochs: int = 20, seed: int = 0,
                   n_val: int = 400) -> dict[str, float]:
    """Fine-tune on n_train sentences that use only side-a words, then evaluate on fresh sentences
    with side-a words ("seen") and with their synonyms from side b ("unseen").
    """
    trx, try_, unseen_x, unseen_y = make_task(n_train, n_val, vocab, seed=seed, val_side="b")
    _, _, seen_x, seen_y = make_task(n_train, n_val, vocab, seed=seed, val_side="a")
    model = clone_classifier(pretrained, cfg, len(TOPIC_NAMES), pool, seed=seed)
    set_trainable(model, mode)
    fit(model, trx, try_, epochs=epochs, lr_encoder=lr_encoder, seed=seed)
    out = {"trainable": count_params(model)[0], "train": accuracy(model, trx, try_),
           "seen": accuracy(model, seen_x, seen_y), "unseen": accuracy(model, unseen_x, unseen_y)}
    if pretrained is not None:
        out["drift"] = weight_drift(model, pretrained)
    return out
