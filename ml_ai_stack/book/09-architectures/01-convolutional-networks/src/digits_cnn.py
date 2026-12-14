"""A small CNN for scikit-learn's 8x8 digits, trained in a few seconds on a CPU."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn


def load_digit_tensors(seed: int = 0, test_size: float = 0.25):
    """Digits as float tensors of shape (N, 1, 8, 8) scaled to [0, 1], split stratified."""
    X, y = load_digits(return_X_y=True)
    X = (X / 16.0).astype(np.float32).reshape(-1, 1, 8, 8)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)
    return (torch.from_numpy(X_tr), torch.from_numpy(y_tr).long(),
            torch.from_numpy(X_te), torch.from_numpy(y_te).long())


class DigitsCNN(nn.Module):
    """conv(1->16) -> ReLU -> conv(16->32) -> ReLU -> maxpool 2 -> linear(32*4*4 -> 10)."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.head = nn.Linear(32 * 4 * 4, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x).flatten(1))


def count_params(model: nn.Module) -> int:
    """Total number of trainable numbers."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_classifier(model: nn.Module, X_tr, y_tr, epochs: int = 15, lr: float = 3e-3,
                     batch_size: int = 64, seed: int = 0) -> list[float]:
    """Train with Adam and cross-entropy; return the mean training loss of each epoch."""
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(seed)
    losses = []
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(X_tr), generator=gen)
        total = 0.0
        for start in range(0, len(X_tr), batch_size):
            idx = perm[start:start + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(X_tr[idx]), y_tr[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        losses.append(total / len(X_tr))
    return losses


@torch.no_grad()
def accuracy(model: nn.Module, X, y) -> float:
    """Fraction of examples whose highest-scoring class is the label."""
    model.eval()
    return (model(X).argmax(1) == y).float().mean().item()
