"""Buffers and device-agnostic code (chapter 8.5, Steps 12 and 13)."""
from __future__ import annotations

import torch
from torch import nn


class BufferDemo(nn.Module):
    """One parameter, one persistent buffer, one non-persistent buffer, one plain tensor."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(3))
        self.register_buffer("running_mean", torch.zeros(3))
        self.register_buffer("scratch", torch.arange(3.0), persistent=False)
        self.plain = torch.full((3,), 5.0)          # NOT registered: invisible to .to() and state_dict

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.running_mean) * self.weight + self.scratch + self.plain


def pick_device() -> torch.device:
    """CUDA if available, else Apple's MPS if available, else the CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_epoch_on(model: nn.Module, loader, optimizer: torch.optim.Optimizer, loss_fn: nn.Module,
                   device: torch.device | str) -> float:
    """One epoch with every batch moved to `device` inside the loop; returns the mean loss."""
    model.train()
    total, n = 0.0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)       # .to on a tensor RETURNS a new tensor
        optimizer.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(yb)
        n += len(yb)
    return total / n
