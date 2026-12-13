"""Reusable PyTorch building blocks from chapter 8.5: a dataset, a model,
and a training loop for the scikit-learn digits data."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset


class ArrayDataset(Dataset):
    """Wrap feature and label arrays as a map-style Dataset of (x, y) pairs."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        if len(X) != len(y):
            raise ValueError("X and y must have the same length")
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[i], self.y[i]


def digits_split(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Digits scaled to [0, 1], stratified 75/25 split: X_tr, X_te, y_tr, y_te."""
    X, y = load_digits(return_X_y=True)
    return train_test_split(X / 16.0, y, test_size=0.25, random_state=seed, stratify=y)


def make_loaders(batch_size: int = 64, seed: int = 0) -> tuple[DataLoader, DataLoader]:
    """Shuffled training loader (seeded) and an unshuffled test loader."""
    X_tr, X_te, y_tr, y_te = digits_split()
    g = torch.Generator().manual_seed(seed)
    train = DataLoader(ArrayDataset(X_tr, y_tr), batch_size=batch_size, shuffle=True, generator=g)
    test = DataLoader(ArrayDataset(X_te, y_te), batch_size=256, shuffle=False)
    return train, test


class MLP(nn.Module):
    """Linear -> ReLU -> ... -> Linear. Outputs logits (no softmax)."""

    def __init__(self, sizes: list[int]):
        super().__init__()
        layers: list[nn.Module] = []
        for i, (m, n) in enumerate(zip(sizes[:-1], sizes[1:])):
            layers.append(nn.Linear(m, n))
            if i < len(sizes) - 2:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_one_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer,
                    loss_fn: nn.Module) -> float:
    """One pass over the loader; returns the example-weighted mean training loss."""
    model.train()
    total, n = 0.0, 0
    for xb, yb in loader:
        optimizer.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(yb)
        n += len(yb)
    return total / n


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, loss_fn: nn.Module) -> tuple[float, float]:
    """(mean loss, accuracy) over the loader, in eval mode and without gradients."""
    model.eval()
    total, correct, n = 0.0, 0, 0
    for xb, yb in loader:
        logits = model(xb)
        total += loss_fn(logits, yb).item() * len(yb)
        correct += (logits.argmax(dim=1) == yb).sum().item()
        n += len(yb)
    return total / n, correct / n


def fit(model: nn.Module, train_loader: DataLoader, test_loader: DataLoader,
        optimizer: torch.optim.Optimizer, epochs: int,
        loss_fn: nn.Module | None = None) -> list[dict[str, float]]:
    """Train for `epochs`; return one dict of metrics per epoch."""
    loss_fn = loss_fn or nn.CrossEntropyLoss()
    history = []
    for epoch in range(1, epochs + 1):
        tr = train_one_epoch(model, train_loader, optimizer, loss_fn)
        te_loss, te_acc = evaluate(model, test_loader, loss_fn)
        history.append({"epoch": epoch, "train_loss": tr, "test_loss": te_loss, "test_acc": te_acc})
    return history
