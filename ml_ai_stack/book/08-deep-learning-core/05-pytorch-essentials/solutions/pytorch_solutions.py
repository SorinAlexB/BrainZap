"""Reference solutions for the chapter 8.5 exercises.

Exercise 4 (why divide). CrossEntropyLoss averages over its batch. The mean
over the full batch equals the average of the micro-batch means (for equal
micro-batch sizes), i.e. their sum divided by `micro`. backward() adds
gradients, so each micro-batch loss must be divided by `micro` for the sum
to equal the full-batch gradient.
"""
from __future__ import annotations

import copy

import torch
from torch import nn
from torch.utils.data import Dataset

from torch_essentials import evaluate, train_one_epoch


def standardize(X: torch.Tensor) -> torch.Tensor:
    mean = X.mean(dim=0, keepdim=True)
    std = X.std(dim=0, unbiased=False, keepdim=True)
    return (X - mean) / torch.where(std > 0, std, torch.ones_like(std))


def freeze_first_layer_and_step(model: nn.Module, xb: torch.Tensor, yb: torch.Tensor, lr: float) -> int:
    first = next(m for m in model.modules() if isinstance(m, nn.Linear))
    for p in first.parameters():
        p.requires_grad_(False)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(trainable, lr=lr)
    opt.zero_grad()
    nn.functional.cross_entropy(model(xb), yb).backward()
    opt.step()
    return sum(p.numel() for p in trainable)


class NoisyDigits(Dataset):
    """Images plus fresh Gaussian noise on every access, from a seeded generator."""

    def __init__(self, X, y, sigma: float, seed: int = 0):
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.long)
        self.sigma = sigma
        self.gen = torch.Generator().manual_seed(seed)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i):
        noise = torch.randn(self.X.shape[1], generator=self.gen) * self.sigma
        return self.X[i] + noise, self.y[i]


def accumulation_matches(model_fn, X: torch.Tensor, y: torch.Tensor, micro: int) -> float:
    loss_fn = nn.CrossEntropyLoss()
    torch.manual_seed(0)
    full = model_fn()
    loss_fn(full(X), y).backward()
    torch.manual_seed(0)
    acc = model_fn()
    for Xs, ys in zip(X.chunk(micro), y.chunk(micro)):
        (loss_fn(acc(Xs), ys) / micro).backward()
    return max((p.grad - q.grad).abs().max().item() for p, q in zip(full.parameters(), acc.parameters()))


def fit_keep_best(model, train_loader, val_loader, optimizer, epochs: int):
    loss_fn = nn.CrossEntropyLoss()
    best_loss, best_epoch, best_state, history = float("inf"), 0, None, []
    for epoch in range(1, epochs + 1):
        train_one_epoch(model, train_loader, optimizer, loss_fn)
        val_loss, val_acc = evaluate(model, val_loader, loss_fn)
        history.append({"epoch": epoch, "val_loss": val_loss, "val_acc": val_acc})
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return best_epoch, history
