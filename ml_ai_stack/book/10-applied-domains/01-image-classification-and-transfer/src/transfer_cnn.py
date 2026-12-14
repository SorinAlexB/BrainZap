"""Image classification and transfer learning on small, offline data (chapter 10.1).

Source task: classify digits 0-4. Target task: classify digits 5-9 from only a
few labelled images. Both use scikit-learn's bundled 8x8 digits, pasted at a
random position on a larger noisy canvas so that the task needs real features.
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.datasets import load_digits
from torch import nn


def load_digit_tasks(n_per_class: int = 5, seed: int = 0) -> dict[str, torch.Tensor]:
    """Split sklearn digits into a source task (0-4) and a few-shot target task (5-9).

    Returns 8x8 float images of shape (N, 1, 8, 8) in [0, 1] and int64 labels
    remapped to 0..4 for both tasks. Keys: xs_train, ys_train, xs_test, ys_test
    (source, 80/20 split) and xt_train, yt_train, xt_test, yt_test (target, with
    `n_per_class` training images per class and the rest for testing).
    """
    digits = load_digits()
    x = digits.images.astype(np.float32) / 16.0
    y = digits.target
    rng = np.random.default_rng(seed)
    out: dict[str, list] = {k: [] for k in
                            ["xs_train", "ys_train", "xs_test", "ys_test",
                             "xt_train", "yt_train", "xt_test", "yt_test"]}
    for label in range(10):
        idx = rng.permutation(np.flatnonzero(y == label))
        if label < 5:
            cut = int(0.8 * len(idx))
            parts = {"s_train": idx[:cut], "s_test": idx[cut:]}
            new = label
        else:
            parts = {"t_train": idx[:n_per_class], "t_test": idx[n_per_class:]}
            new = label - 5
        for name, ids in parts.items():
            out["x" + name].append(x[ids])
            out["y" + name].append(np.full(len(ids), new))
    result = {}
    for k, v in out.items():
        arr = np.concatenate(v)
        if k.startswith("x"):
            result[k] = torch.tensor(arr).unsqueeze(1)
        else:
            result[k] = torch.tensor(arr, dtype=torch.int64)
    return result


def make_cluttered(images: torch.Tensor, seed: int, copies: int = 1,
                   canvas: int = 16, noise: float = 0.15) -> torch.Tensor:
    """Paste each (1, 8, 8) image at a random spot of a canvas x canvas image, add noise.

    With copies > 1 every image is pasted several times at different positions
    (each copy in the same order as the input, so labels repeat with `.repeat`).
    """
    rng = np.random.default_rng(seed)
    src = images.repeat(copies, 1, 1, 1).numpy()
    n, _, h, w = src.shape
    out = np.zeros((n, 1, canvas, canvas), dtype=np.float32)
    for i in range(n):
        r, c = rng.integers(0, canvas - h + 1, size=2)
        out[i, 0, r:r + h, c:c + w] = src[i, 0]
    out += noise * rng.standard_normal(out.shape).astype(np.float32)
    return torch.tensor(out)


class SmallCNN(nn.Module):
    """Three conv blocks and a global max pool (the backbone, `features`), then a linear `head`."""

    def __init__(self, n_classes: int = 5, width: int = 16):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, width, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(width, 2 * width, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(2 * width, 4 * width, 3, padding=1), nn.ReLU(),
            nn.AdaptiveMaxPool2d(1), nn.Flatten(),
        )
        self.head = nn.Linear(4 * width, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def freeze(module: nn.Module) -> None:
    """Stop gradient updates for every parameter of `module`."""
    for p in module.parameters():
        p.requires_grad_(False)


def count_params(model: nn.Module, trainable_only: bool = False) -> int:
    """Number of parameters (optionally only those the optimizer will update)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


def train(model: nn.Module, x: torch.Tensor, y: torch.Tensor, epochs: int = 30,
          lr: float = 1e-3, batch_size: int = 32, seed: int = 0,
          param_groups: list[dict] | None = None) -> list[float]:
    """Train with Adam and cross-entropy. Return the mean training loss of each epoch.

    `param_groups` gives different learning rates to different parts of the
    model (discriminative fine-tuning); by default every trainable parameter
    uses `lr`.
    """
    gen = torch.Generator().manual_seed(seed)
    groups = param_groups or [{"params": [p for p in model.parameters() if p.requires_grad]}]
    opt = torch.optim.Adam(groups, lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    history = []
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(x), generator=gen)
        total = 0.0
        for start in range(0, len(x), batch_size):
            idx = perm[start:start + batch_size]
            loss = loss_fn(model(x[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        history.append(total / len(x))
    return history


@torch.no_grad()
def predict(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Predicted class index for each image."""
    model.eval()
    return model(x).argmax(dim=1)


def accuracy(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    """Fraction of images classified correctly."""
    return (predict(model, x) == y).float().mean().item()


@torch.no_grad()
def extract_features(model: nn.Module, x: torch.Tensor) -> np.ndarray:
    """Backbone output (the input to the head) as a NumPy array."""
    model.eval()
    return model.features(x).numpy()


def confusion_matrix_scratch(y_true, y_pred, n_classes: int) -> np.ndarray:
    """Counts c[i, j] = number of examples with true class i predicted as class j."""
    c = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(np.asarray(y_true), np.asarray(y_pred)):
        c[t, p] += 1
    return c
