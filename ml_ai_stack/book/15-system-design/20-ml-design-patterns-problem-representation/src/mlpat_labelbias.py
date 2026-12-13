"""Label bias and multitask learning with soft parameter sharing (chapter 15.20)."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from mlpat_reframing import mlp


def make_catalogue(n: int, seed: int = 0) -> dict[str, np.ndarray]:
    """Synthetic video catalogue with two visible features and a hidden truth.

    sensational (s) and depth (d) are both in [0, 1]. A viewer clicks with probability 0.05 + 0.9 s, and
    if they click they watch a fraction 0.9 d (1 - 0.8 s) of a video of `length` minutes. So the
    sensational items get the most clicks and lose most of the watch time.
    """
    rng = np.random.default_rng(seed)
    s, d = rng.uniform(0, 1, n), rng.uniform(0, 1, n)
    length = rng.uniform(5, 15, n)
    p_click = 0.05 + 0.9 * s
    frac = 0.9 * d * (1 - 0.8 * s)
    return {"s": s, "d": d, "length": length, "p_click": p_click, "frac": frac,
            "watch": p_click * frac * length, "X": np.c_[s, d, length]}


def simulate_impressions(cat: dict[str, np.ndarray], idx: np.ndarray, per_item: int, seed: int) -> dict[str, np.ndarray]:
    """Show items `idx` to `per_item` viewers each. Returns click (0/1) and watched minutes per impression."""
    rng = np.random.default_rng(seed)
    rep = np.repeat(idx, per_item)
    click = (rng.random(len(rep)) < cat["p_click"][rep]).astype(float)
    minutes = click * cat["frac"][rep] * cat["length"][rep] * rng.uniform(0.8, 1.2, len(rep))
    return {"item": rep, "click": click, "minutes": minutes}


def expected_watch_of_top(cat: dict[str, np.ndarray], scores: np.ndarray, k: int) -> float:
    """Total true expected watch minutes per viewer of the k items with the highest scores."""
    top = np.argsort(-scores)[:k]
    return float(cat["watch"][top].sum())


class SoftSharedPair(nn.Module):
    """Two networks with the same shape, one per task, tied by an L2 penalty on the weight difference."""

    def __init__(self, n_in: int, hidden: int = 32):
        super().__init__()
        self.a, self.b = mlp(n_in, 1, hidden), mlp(n_in, 1, hidden)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.a(x)[:, 0], self.b(x)[:, 0]

    def tie_penalty(self) -> torch.Tensor:
        """Sum of squared differences between corresponding parameters of the two networks."""
        return sum(((pa - pb) ** 2).sum() for pa, pb in zip(self.a.parameters(), self.b.parameters()))


class HardSharedPair(nn.Module):
    """One shared trunk and two linear heads."""

    def __init__(self, n_in: int, hidden: int = 32):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.ha, self.hb = nn.Linear(hidden, 1), nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(x)
        return self.ha(h)[:, 0], self.hb(h)[:, 0]


def make_related_tasks(n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two regression tasks over the same input that share a common curve: y_a = f(x), y_b = f(x) + 0.5 x_0."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, (n, 2))
    f = np.sin(3 * x[:, 0]) + x[:, 1] ** 2
    return x, f + rng.normal(0, 0.1, n), f + 0.5 * x[:, 0] + rng.normal(0, 0.1, n)


def fit_pair(model: nn.Module, x, ya, yb, tie: float = 0.0, epochs: int = 400, seed: int = 0, lr: float = 1e-2):
    """Train both tasks jointly on the sum of two squared errors (+ tie * penalty if the model has one)."""
    torch.manual_seed(seed)
    X = torch.tensor(x, dtype=torch.float32)
    A, B = torch.tensor(ya, dtype=torch.float32), torch.tensor(yb, dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr)
    for _ in range(epochs):
        opt.zero_grad()
        pa, pb = model(X)
        loss = nn.functional.mse_loss(pa, A) + nn.functional.mse_loss(pb, B)
        if tie and hasattr(model, "tie_penalty"):
            loss = loss + tie * model.tie_penalty()
        loss.backward()
        opt.step()
    return model


def pair_mse(model: nn.Module, x, ya, yb) -> float:
    """Mean of the two tasks' test mean squared errors."""
    with torch.no_grad():
        pa, pb = model(torch.tensor(x, dtype=torch.float32))
    return float((np.mean((pa.numpy() - ya) ** 2) + np.mean((pb.numpy() - yb) ** 2)) / 2)
