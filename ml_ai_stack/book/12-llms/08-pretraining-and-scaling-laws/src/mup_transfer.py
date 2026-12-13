"""Learning-rate transfer across widths: standard parametrisation versus a muP-style one (chapter 12.8, Step 9).

The network is a 3-layer ReLU MLP trained with Adam on a synthetic regression task. Under the
standard parametrisation (SP) every layer uses the same learning rate. The muP-style rule
(Yang et al. 2022, the Adam row of their table) keeps the input layer's rate, divides the
hidden layer's rate by width / base_width, zero-initialises the readout, and multiplies the
output by base_width / width.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def regression_task(n: int = 256, d: int = 16, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """A fixed teacher: y = tanh(X A) @ b, so the target does not depend on the student's width."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=g)
    a = torch.randn(d, 8, generator=g) / d ** 0.5
    b = torch.randn(8, generator=g)
    return x, torch.tanh(x @ a) @ b


class WidthMLP(nn.Module):
    def __init__(self, d_in: int, width: int, mup: bool, base_width: int = 32) -> None:
        super().__init__()
        self.inp, self.hid = nn.Linear(d_in, width), nn.Linear(width, width)
        self.out = nn.Linear(width, 1, bias=False)
        self.mult = base_width / width if mup else 1.0
        if mup:
            nn.init.zeros_(self.out.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.hid(torch.relu(self.inp(x))))
        return self.out(h).squeeze(-1) * self.mult


def layer_lrs(lr: float, width: int, mup: bool, base_width: int = 32) -> dict[str, float]:
    """Learning rate of each layer: equal under SP; hidden layer scaled by base/width under muP."""
    return {"inp": lr, "hid": lr * base_width / width if mup else lr, "out": lr}


def run_loss(width: int, lr: float, mup: bool, steps: int = 150, seed: int = 0,
                     base_width: int = 32) -> float:
    """Geometric-mean training MSE over a full-batch Adam run (diverged steps count as e^20)."""
    x, y = regression_task()
    torch.manual_seed(seed)
    net = WidthMLP(x.shape[1], width, mup, base_width)
    rates = layer_lrs(lr, width, mup, base_width)
    opt = torch.optim.Adam([{"params": getattr(net, k).parameters(), "lr": r} for k, r in rates.items()])
    logs = []
    for _ in range(steps):
        loss = ((net(x) - y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        logs.append(math.log(loss.item()) if math.isfinite(loss.item()) else 20.0)
    # average log loss over the run: smoother than the last value, which Adam jitters
    return math.exp(sum(logs) / len(logs))


def lr_sweep(widths: list[int], lrs: list[float], mup: bool, seeds: tuple[int, ...] = (0, 1, 2),
             steps: int = 150) -> dict[int, list[float]]:
    """Mean log of the run loss for each width and learning rate."""
    return {w: [sum(math.log(run_loss(w, lr, mup, steps, s)) for s in seeds) / len(seeds) for lr in lrs]
            for w in widths}


def best_lr_index(curve: list[float]) -> int:
    return min(range(len(curve)), key=curve.__getitem__)


# ---- the data-limits arithmetic from the idea paragraphs ----

def max_params_for_data(tokens: float, tokens_per_param: float = 20.0) -> float:
    """Largest model whose compute-optimal token count (about 20 per parameter) fits in `tokens`."""
    return tokens / tokens_per_param


def tokens_for_params(n_params: float, tokens_per_param: float = 20.0) -> float:
    return n_params * tokens_per_param
