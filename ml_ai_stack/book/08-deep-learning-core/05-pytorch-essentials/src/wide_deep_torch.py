"""Chapter 8.5: models with several inputs (wide and deep paths) and several outputs (heads)."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset


def make_wide_deep_data(n: int = 2000, seed: int = 0, n_noise: int = 20, label_noise: float = 0.3) -> dict[str, np.ndarray]:
    """Standard-normal features. Columns 0-2 act linearly (the 'wide' part); columns 3-6 act through a curve and an
    interaction (the 'deep' part); the last n_noise columns do nothing.

    y     = linear + nonlinear + noise(label_noise)
    y_aux = linear + nonlinear + independent noise(label_noise): a second noisy measurement of the same signal
    label = 1 where the noiseless signal is above its median (a classification target on the same rows)
    """
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 7 + n_noise))
    linear = X[:, :3] @ np.array([1.5, -1.0, 0.7])
    nonlinear = 2.0 * np.sin(1.5 * X[:, 3]) + 1.5 * X[:, 4] * X[:, 5] + np.tanh(2 * X[:, 6])
    signal = linear + nonlinear
    return {"X": X, "y": signal + rng.normal(0, label_noise, n),
            "y_aux": signal + rng.normal(0, label_noise, n),
            "label": (signal > np.median(signal)).astype(np.int64)}


class WideDeep(nn.Module):
    """Wide & Deep (Cheng et al. 2016): the raw wide features skip straight to the output layer, next to a deep MLP.

    forward(x_wide, x_deep=None): with one input, both paths see the same features. The output layer sees
    [x_wide, deep(x_deep)] concatenated and returns one number per row.
    """

    def __init__(self, n_wide: int, n_deep: int, hidden: int = 32):
        super().__init__()
        self.deep = nn.Sequential(nn.Linear(n_deep, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.out = nn.Linear(n_wide + hidden, 1)

    def forward(self, x_wide: torch.Tensor, x_deep: torch.Tensor | None = None) -> torch.Tensor:
        x_deep = x_wide if x_deep is None else x_deep
        return self.out(torch.cat([x_wide, self.deep(x_deep)], dim=1)).squeeze(1)


class TwoInputDataset(Dataset):
    """Each item is ((x_wide, x_deep), y): a different column subset for each path."""

    def __init__(self, X: np.ndarray, y: np.ndarray, wide_cols, deep_cols):
        X = torch.as_tensor(X, dtype=torch.float32)
        self.x_wide, self.x_deep = X[:, list(wide_cols)], X[:, list(deep_cols)]
        self.y = torch.as_tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):
        return (self.x_wide[i], self.x_deep[i]), self.y[i]


class MultiHeadNet(nn.Module):
    """A shared trunk and two heads: `main` (one number) and `aux` (one number, or n_classes logits)."""

    def __init__(self, n_in: int, hidden: int = 32, aux_outputs: int = 1):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.main = nn.Linear(hidden, 1)
        self.aux = nn.Linear(hidden, aux_outputs)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(x)
        return self.main(h).squeeze(1), self.aux(h)


def weighted_loss(losses: list[torch.Tensor], weights: list[float]) -> torch.Tensor:
    """sum_k weight_k * loss_k, the single scalar that backward() is called on."""
    return sum(w * l for w, l in zip(weights, losses))


class WideOnly(nn.Module):
    """A linear model on the wide input (a baseline with the same call signature as WideDeep)."""

    def __init__(self, n_wide: int):
        super().__init__()
        self.out = nn.Linear(n_wide, 1)

    def forward(self, x_wide: torch.Tensor, x_deep: torch.Tensor | None = None) -> torch.Tensor:
        return self.out(x_wide).squeeze(1)


class DeepOnly(nn.Module):
    """An MLP on the deep input only (ignores the wide input)."""

    def __init__(self, n_deep: int, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_deep, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 1))

    def forward(self, x_wide: torch.Tensor, x_deep: torch.Tensor | None = None) -> torch.Tensor:
        return self.net(x_wide if x_deep is None else x_deep).squeeze(1)


def train_two_input(model: nn.Module, loader, epochs: int = 40, lr: float = 0.01) -> nn.Module:
    """Mini-batch Adam on mean squared error for batches ((x_wide, x_deep), y)."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        for (xw, xd), y in loader:
            opt.zero_grad()
            nn.functional.mse_loss(model(xw, xd), y).backward()
            opt.step()
    return model


def mse_on(model: nn.Module, dataset: TwoInputDataset) -> float:
    with torch.no_grad():
        return float(nn.functional.mse_loss(model(dataset.x_wide, dataset.x_deep), dataset.y))


def train_heads(X: torch.Tensor, y: torch.Tensor, y_aux: torch.Tensor, label: torch.Tensor, n_main: int, n_aux: int,
                aux_kind: str, aux_weight: float, seed: int, epochs: int = 400, hidden: int = 32) -> MultiHeadNet:
    """Fit a MultiHeadNet. The main head learns y on the first n_main rows; the auxiliary head learns the
    second measurement ("reg") or the class label ("class") on the first n_aux rows.
    loss = (1 - aux_weight) * main + aux_weight * aux. aux_kind="none" trains the main head alone.
    """
    torch.manual_seed(seed)
    net = MultiHeadNet(X.shape[1], hidden, aux_outputs=2 if aux_kind == "class" else 1)
    opt = torch.optim.Adam(net.parameters(), lr=0.01)
    for _ in range(epochs):
        opt.zero_grad()
        main_loss = nn.functional.mse_loss(net(X[:n_main])[0], y[:n_main])
        if aux_kind == "none":
            loss = main_loss
        else:
            aux_out = net(X[:n_aux])[1]
            aux_loss = (nn.functional.cross_entropy(aux_out, label[:n_aux]) if aux_kind == "class"
                        else nn.functional.mse_loss(aux_out.squeeze(1), y_aux[:n_aux]))
            loss = weighted_loss([main_loss, aux_loss], [1 - aux_weight, aux_weight])
        loss.backward()
        opt.step()
    return net
