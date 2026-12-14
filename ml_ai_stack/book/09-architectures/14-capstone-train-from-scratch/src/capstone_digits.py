"""Capstone helpers: a small CNN for 8x8 digits and the pieces of a training recipe around it
(honest splits, sanity checks, overfit-one-batch, LR range test, warmup+cosine schedule,
shift augmentation, early stopping, error analysis).
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

# ---- data -----------------------------------------------------------------------------------------


@dataclass
class Split:
    """Standardized tensors: images (N, 1, 8, 8) and integer labels, for train / validation / test."""

    Xtr: torch.Tensor
    ytr: torch.Tensor
    Xva: torch.Tensor
    yva: torch.Tensor
    Xte: torch.Tensor
    yte: torch.Tensor
    mean: float
    std: float
    idx_te: np.ndarray = field(repr=False, default_factory=lambda: np.array([]))


def split_digits(seed: int = 0, n_train: int | None = None) -> Split:
    """60 / 20 / 20 stratified split of load_digits (then, if n_train is given, the training part is cut to a stratified
    subset of that size to mimic a small labelled set; validation and test stay full). Pixels are scaled to [0, 1], then standardized with the
    mean and std of the TRAINING images only (never of validation or test data)."""
    X, y = load_digits(return_X_y=True)
    X = (X / 16.0).astype(np.float32)
    idx = np.arange(len(y))
    i_tr, i_rest = train_test_split(idx, test_size=0.4, stratify=y, random_state=seed)
    i_va, i_te = train_test_split(i_rest, test_size=0.5, stratify=y[i_rest], random_state=seed)
    if n_train is not None:
        i_tr, _ = train_test_split(i_tr, train_size=n_train, stratify=y[i_tr], random_state=seed)
    mean, std = float(X[i_tr].mean()), float(X[i_tr].std())

    def pack(i: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.from_numpy(((X[i] - mean) / std).reshape(-1, 1, 8, 8)), torch.from_numpy(y[i]).long()

    (Xtr, ytr), (Xva, yva), (Xte, yte) = pack(i_tr), pack(i_va), pack(i_te)
    return Split(Xtr, ytr, Xva, yva, Xte, yte, mean, std, i_te)


# ---- model ----------------------------------------------------------------------------------------


class SmallCNN(nn.Module):
    """conv3x3(1->w) - BN - ReLU - conv3x3(w->2w) - BN - ReLU - maxpool2 - dropout - linear(2w*4*4 -> 10)."""

    def __init__(self, width: int = 8, dropout: float = 0.0) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, width, 3, padding=1), nn.BatchNorm2d(width), nn.ReLU(),
            nn.Conv2d(width, 2 * width, 3, padding=1), nn.BatchNorm2d(2 * width), nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * width * 4 * 4, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.drop(self.features(x).flatten(1)))


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---- augmentation and schedule --------------------------------------------------------------------


def random_shift(x: torch.Tensor, max_shift: int, gen: torch.Generator) -> torch.Tensor:
    """Move each image by an independent random (dy, dx) in [-max_shift, max_shift]; vacated pixels get
    the image's own minimum (the background after standardization)."""
    if max_shift == 0:
        return x
    n, _, h, w = x.shape
    pad_val = x.amin(dim=(1, 2, 3), keepdim=True)
    padded = pad_val.expand(n, 1, h + 2 * max_shift, w + 2 * max_shift).clone()
    padded[:, :, max_shift:max_shift + h, max_shift:max_shift + w] = x
    off = torch.randint(0, 2 * max_shift + 1, (n, 2), generator=gen)
    out = torch.empty_like(x)
    for i in range(n):
        dy, dx = int(off[i, 0]), int(off[i, 1])
        out[i] = padded[i, :, dy:dy + h, dx:dx + w]
    return out


def warmup_cosine(step: int, total: int, warmup: int) -> float:
    """Multiplier on the peak learning rate: linear 0 -> 1 over `warmup` steps, then cosine 1 -> 0."""
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


# ---- evaluation -----------------------------------------------------------------------------------


@torch.no_grad()
def evaluate(model: nn.Module, X: torch.Tensor, y: torch.Tensor) -> tuple[float, float, torch.Tensor]:
    """(mean cross-entropy, accuracy, class probabilities) in eval mode."""
    model.eval()
    logits = model(X)
    return F.cross_entropy(logits, y).item(), (logits.argmax(1) == y).float().mean().item(), logits.softmax(1)


# ---- recipe steps ---------------------------------------------------------------------------------


def initial_loss(model: nn.Module, X: torch.Tensor, y: torch.Tensor) -> float:
    """Cross-entropy of the untrained model; for 10 balanced classes and small initial logits it should be about ln 10."""
    return evaluate(model, X, y)[0]


def overfit_batch(model: nn.Module, X: torch.Tensor, y: torch.Tensor, steps: int = 100, lr: float = 1e-2) -> list[float]:
    """Train on one fixed small batch (train mode off for BN/dropout noise) and return the loss at every step.
    A healthy pipeline drives it to ~0."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    model.train()
    for _ in range(steps):
        loss = F.cross_entropy(model(X), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


def lr_range_test(make_model, X: torch.Tensor, y: torch.Tensor, lr_min: float = 1e-5, lr_max: float = 1.0,
                  steps: int = 80, batch_size: int = 64, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Raise the learning rate geometrically from lr_min to lr_max, one minibatch per step, and record the loss.
    Returns (lrs, exponentially smoothed losses)."""
    torch.manual_seed(seed)
    model = make_model()
    opt = torch.optim.Adam(model.parameters(), lr=lr_min)
    gen = torch.Generator().manual_seed(seed)
    lrs = np.geomspace(lr_min, lr_max, steps)
    losses, smooth = [], None
    model.train()
    for lr in lrs:
        for g in opt.param_groups:
            g["lr"] = float(lr)
        idx = torch.randint(0, len(X), (batch_size,), generator=gen)
        loss = F.cross_entropy(model(X[idx]), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        smooth = loss.item() if smooth is None else 0.8 * smooth + 0.2 * loss.item()
        losses.append(smooth)
        if not math.isfinite(smooth) or smooth > 20:
            losses.extend([float("nan")] * (steps - len(losses)))
            break
    return lrs, np.array(losses)


def suggest_lr(lrs: np.ndarray, losses: np.ndarray) -> float:
    """Common rule of thumb: one tenth of the learning rate at which the smoothed loss is lowest."""
    return float(lrs[int(np.nanargmin(losses))] / 10.0)


@dataclass
class Config:
    width: int = 8
    dropout: float = 0.0
    lr: float = 3e-3
    weight_decay: float = 0.0
    epochs: int = 40
    batch_size: int = 64
    schedule: bool = True          # warmup + cosine, or constant
    shift: int = 0                 # augmentation: random shifts of up to this many pixels
    patience: int | None = None    # early stopping: epochs without validation improvement; None = never stop
    seed: int = 0


def train(split: Split, cfg: Config) -> tuple[nn.Module, dict[str, list[float]]]:
    """Train with AdamW; returns the model restored to its best validation epoch and the per-epoch history
    (train_loss, val_loss, val_acc, lr, train_acc measured on un-augmented training data in eval mode)."""
    torch.manual_seed(cfg.seed)
    model = SmallCNN(cfg.width, cfg.dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = math.ceil(len(split.Xtr) / cfg.batch_size)
    total, warm = cfg.epochs * steps_per_epoch, max(1, int(0.1 * cfg.epochs * steps_per_epoch))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, (lambda s: warmup_cosine(s, total, warm)) if cfg.schedule else (lambda s: 1.0))
    gen = torch.Generator().manual_seed(cfg.seed)
    hist: dict[str, list[float]] = {k: [] for k in ("train_loss", "train_acc", "val_loss", "val_acc", "lr")}
    best, best_state, since = float("inf"), copy.deepcopy(model.state_dict()), 0
    for _ in range(cfg.epochs):
        model.train()
        run = 0.0
        for idx in torch.randperm(len(split.Xtr), generator=gen).split(cfg.batch_size):
            xb = random_shift(split.Xtr[idx], cfg.shift, gen)
            loss = F.cross_entropy(model(xb), split.ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            run += loss.item() * len(idx)
        va_loss, va_acc, _ = evaluate(model, split.Xva, split.yva)
        _, tr_acc, _ = evaluate(model, split.Xtr, split.ytr)
        for k, v in zip(hist, (run / len(split.Xtr), tr_acc, va_loss, va_acc, opt.param_groups[0]["lr"])):
            hist[k].append(v)
        if va_loss < best - 1e-4:
            best, best_state, since = va_loss, copy.deepcopy(model.state_dict()), 0
        else:
            since += 1
            if cfg.patience is not None and since >= cfg.patience:
                break
    model.load_state_dict(best_state)
    return model, hist


# ---- error analysis -------------------------------------------------------------------------------


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 10) -> np.ndarray:
    """cm[i, j] = number of examples of true class i predicted as j."""
    cm = np.zeros((n_classes, n_classes), dtype=int)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return cm


def top_confusions(cm: np.ndarray, k: int = 3) -> list[tuple[int, int, int]]:
    """The k largest off-diagonal entries as (true class, predicted class, count), largest first."""
    off = cm.copy()
    np.fill_diagonal(off, 0)
    order = np.argsort(-off, axis=None, kind="stable")[:k]
    return [(int(i // cm.shape[1]), int(i % cm.shape[1]), int(off.flat[i])) for i in order if off.flat[i] > 0]


def per_class_recall(cm: np.ndarray) -> np.ndarray:
    return np.diag(cm) / np.maximum(cm.sum(1), 1)


def expected_calibration_error(probs: np.ndarray, y: np.ndarray, bins: int = 5) -> float:
    """Weighted mean gap between confidence and accuracy over equal-width confidence bins."""
    conf, pred = probs.max(1), probs.argmax(1)
    ece, edges = 0.0, np.linspace(0.0, 1.0, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(ece)


def wilson_interval(correct: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for an accuracy of correct / n."""
    p = correct / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def ascii_digit(img: np.ndarray, mean: float, std: float) -> str:
    """Render one standardized 8x8 image as 8 lines of text, darker characters for brighter pixels."""
    raw = np.clip(np.asarray(img).reshape(8, 8) * std + mean, 0, 1)
    shades = " .:-=+*#%@"
    return "\n".join("".join(shades[min(9, int(v * 10))] * 2 for v in row) for row in raw)
