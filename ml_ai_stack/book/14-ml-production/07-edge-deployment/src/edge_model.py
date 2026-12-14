"""A small digits classifier and numpy inference for it (chapter 14.7)."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


def load_data(seed: int = 0):
    X, y = load_digits(return_X_y=True)
    X = X / 16.0
    return train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)


def make_mlp(sizes=(64, 128, 64, 10), seed: int = 0) -> torch.nn.Sequential:
    torch.manual_seed(seed)
    layers: list[torch.nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(torch.nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(torch.nn.ReLU())
    return torch.nn.Sequential(*layers)


def train(model: torch.nn.Module, X: np.ndarray, y: np.ndarray, epochs: int = 40, lr: float = 3e-3,
          seed: int = 0, masks: dict[int, torch.Tensor] | None = None,
          weight_transform=None) -> torch.nn.Module:
    """Minibatch Adam training. `masks` maps layer index to a 0/1 tensor that is re-applied
    after each step (for pruning). `weight_transform(w)` is applied to each Linear weight in the
    forward pass (for quantization-aware training)."""
    Xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(y)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for idx in torch.randperm(len(Xt), generator=g).split(64):
            opt.zero_grad()
            h = Xt[idx]
            for layer in model:
                if isinstance(layer, torch.nn.Linear):
                    w = weight_transform(layer.weight) if weight_transform else layer.weight
                    h = torch.nn.functional.linear(h, w, layer.bias)
                else:
                    h = layer(h)
            torch.nn.functional.cross_entropy(h, yt[idx]).backward()
            opt.step()
            if masks:
                with torch.no_grad():
                    for i, m in masks.items():
                        model[i].weight.mul_(m)
    return model


def ste_fake_quant(bits: int):
    """Per-row symmetric fake quantization with a straight-through gradient."""
    qmax = 2 ** (bits - 1) - 1

    def f(w: torch.Tensor) -> torch.Tensor:
        s = w.detach().abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / qmax
        wq = torch.clamp(torch.round(w / s), -qmax, qmax) * s
        return w + (wq - w).detach()          # forward: wq, backward: identity
    return f


def linear_weights(model: torch.nn.Sequential) -> list[tuple[np.ndarray, np.ndarray]]:
    return [(m.weight.detach().numpy().astype(np.float64), m.bias.detach().numpy().astype(np.float64))
            for m in model if isinstance(m, torch.nn.Linear)]


def forward_numpy(layers: list[tuple[np.ndarray, np.ndarray]], X: np.ndarray) -> np.ndarray:
    h = X
    for i, (W, b) in enumerate(layers):
        h = h @ W.T + b
        if i < len(layers) - 1:
            h = np.maximum(h, 0)
    return h


def accuracy(layers, X, y) -> float:
    return float((forward_numpy(layers, X).argmax(axis=1) == y).mean())
