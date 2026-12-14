"""Reframing and uncertainty heads (chapter 15.20): regression as classification, bounded outputs, quantiles."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


def make_bimodal(n: int, seed: int = 0, noise: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    """x ~ U(0, 1); y = +-(2 + x) with equal probability, plus Gaussian noise.

    Given x the target has two modes, so its mean (about 0) lies in an empty gap.
    """
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, n)
    sign = rng.choice([-1.0, 1.0], n)
    return x, sign * (2 + x) + rng.normal(0, noise, n)


def conditional_std_bimodal(x: np.ndarray, noise: float = 0.3) -> np.ndarray:
    """Exact sd of y given x for make_bimodal: sqrt((2 + x)^2 + noise^2)."""
    return np.sqrt((2 + x) ** 2 + noise**2)


def bin_edges(lo: float, hi: float, k: int) -> np.ndarray:
    """k equal-width bins on [lo, hi] as k + 1 edges."""
    return np.linspace(lo, hi, k + 1)


def to_bins(y: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Bin index of each y, clipped so values outside the range land in the first or last bin."""
    return np.clip(np.digitize(y, edges) - 1, 0, len(edges) - 2)


def bin_centres(edges: np.ndarray) -> np.ndarray:
    return (edges[:-1] + edges[1:]) / 2


def expected_value(probs: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Mean of the predicted distribution, using the bin centres as values: sum_k p_k c_k."""
    return probs @ bin_centres(edges)


def bounded_output(z: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    """Squash any real number into (lo, hi): lo + (hi - lo) * sigmoid(z)."""
    return lo + (hi - lo) * torch.sigmoid(z)


def mlp(n_in: int, n_out: int, hidden: int = 32) -> nn.Sequential:
    return nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, n_out))


def fit_regressor(x: np.ndarray, y: np.ndarray, epochs: int = 300, seed: int = 0) -> nn.Module:
    """MLP trained with mean squared error: it learns E[y | x]."""
    torch.manual_seed(seed)
    net = mlp(1, 1)
    opt = torch.optim.Adam(net.parameters(), 1e-2)
    X, Y = torch.tensor(x, dtype=torch.float32)[:, None], torch.tensor(y, dtype=torch.float32)[:, None]
    for _ in range(epochs):
        opt.zero_grad()
        nn.functional.mse_loss(net(X), Y).backward()
        opt.step()
    return net


def fit_bin_classifier(x: np.ndarray, y: np.ndarray, edges: np.ndarray, epochs: int = 300, seed: int = 0) -> nn.Module:
    """MLP with one softmax output per bin, trained with cross-entropy."""
    torch.manual_seed(seed)
    net = mlp(1, len(edges) - 1)
    opt = torch.optim.Adam(net.parameters(), 1e-2)
    X = torch.tensor(x, dtype=torch.float32)[:, None]
    T = torch.tensor(to_bins(y, edges))
    for _ in range(epochs):
        opt.zero_grad()
        nn.functional.cross_entropy(net(X), T).backward()
        opt.step()
    return net


def predict_probs(net: nn.Module, x: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return torch.softmax(net(torch.tensor(x, dtype=torch.float32)[:, None]), dim=1).numpy()


def pinball_loss(y: np.ndarray, pred: np.ndarray, tau: float) -> float:
    """Mean pinball (quantile) loss: tau * (y - q) if y >= q, else (1 - tau) * (q - y)."""
    d = np.asarray(y) - np.asarray(pred)
    return float(np.mean(np.maximum(tau * d, (tau - 1) * d)))


def fit_linear_quantile(x: np.ndarray, y: np.ndarray, tau: float, steps: int = 3000, lr: float = 0.05,
                        seed: int = 0) -> tuple[float, float]:
    """Line q(x) = a + b x that minimises the pinball loss, by Adam on the loss itself."""
    torch.manual_seed(seed)
    ab = torch.zeros(2, requires_grad=True)
    opt = torch.optim.Adam([ab], lr)
    X, Y = torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    for _ in range(steps):
        opt.zero_grad()
        d = Y - (ab[0] + ab[1] * X)
        torch.maximum(tau * d, (tau - 1) * d).mean().backward()
        opt.step()
    return float(ab[0].detach()), float(ab[1].detach())


def make_heteroscedastic(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """y = 2x + (0.5 + x) * e with e ~ N(0, 1): the spread grows with x."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 2, n)
    return x, 2 * x + (0.5 + x) * rng.normal(size=n)


def fit_mean_logvar(x: np.ndarray, y: np.ndarray, epochs: int = 400, seed: int = 0) -> nn.Module:
    """MLP with two outputs, a mean and a log-variance, trained with the Gaussian negative log-likelihood."""
    torch.manual_seed(seed)
    net = mlp(1, 2)
    opt = torch.optim.Adam(net.parameters(), 1e-2)
    X, Y = torch.tensor(x, dtype=torch.float32)[:, None], torch.tensor(y, dtype=torch.float32)
    loss_fn = nn.GaussianNLLLoss()
    for _ in range(epochs):
        opt.zero_grad()
        out = net(X)
        loss_fn(out[:, 0], Y, torch.exp(out[:, 1])).backward()
        opt.step()
    return net


def make_stations(n_stations: int = 40, n_rows: int = 400, n_sensors: int = 10, seed: int = 0):
    """Locations in the unit square, each mapped to its nearest station (a class).

    The input is a noisy reading of `n_sensors` fixed beacons (strength falls with distance);
    the target is the station nearest to the unknown location. Returns (features, location, class, stations).
    """
    rng = np.random.default_rng(seed)
    stations = np.random.default_rng(123).uniform(0, 1, (n_stations, 2))
    beacons = np.random.default_rng(321).uniform(0, 1, (n_sensors, 2))
    loc = rng.uniform(0, 1, (n_rows, 2))
    d = np.linalg.norm(loc[:, None] - beacons[None], axis=2)
    feats = np.exp(-3 * d) + rng.normal(0, 0.02, d.shape)
    cls = np.linalg.norm(loc[:, None] - stations[None], axis=2).argmin(1)
    return feats, loc, cls, stations


def nearest_station(points: np.ndarray, stations: np.ndarray) -> np.ndarray:
    """Index of the station closest to each predicted point."""
    return np.linalg.norm(points[:, None] - stations[None], axis=2).argmin(1)


def fit_multi(x: np.ndarray, target: np.ndarray, kind: str, epochs: int = 400, seed: int = 0, hidden: int = 64):
    """Small MLP: kind='regress' (mean squared error on a vector) or 'classify' (cross-entropy on class ids)."""
    torch.manual_seed(seed)
    n_out = target.shape[1] if kind == "regress" else int(target.max()) + 1
    net = mlp(x.shape[1], n_out, hidden)
    opt = torch.optim.Adam(net.parameters(), 1e-2)
    X = torch.tensor(x, dtype=torch.float32)
    T = torch.tensor(target, dtype=torch.float32 if kind == "regress" else torch.long)
    for _ in range(epochs):
        opt.zero_grad()
        out = net(X)
        loss = nn.functional.mse_loss(out, T) if kind == "regress" else nn.functional.cross_entropy(out, T)
        loss.backward()
        opt.step()
    return net
