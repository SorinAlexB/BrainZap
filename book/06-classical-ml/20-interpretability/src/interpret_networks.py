"""Attributions for networks and counterfactual explanations (chapter 6.20, Steps 7 and 8)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_digits


def load_digit_arrays(seed: int = 0, test_frac: float = 0.25):
    """8x8 digits scaled to [0, 1], split at random. Returns Xtr, ytr, Xte, yte (float32 / int64 arrays)."""
    d = load_digits()
    X, y = (d.data / 16.0).astype(np.float32), d.target.astype(np.int64)
    idx = np.random.default_rng(seed).permutation(len(X))
    cut = int(len(X) * (1 - test_frac))
    return X[idx[:cut]], y[idx[:cut]], X[idx[cut:]], y[idx[cut:]]


def train_digit_mlp(Xtr, ytr, hidden: int = 32, epochs: int = 150, seed: int = 0) -> nn.Sequential:
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(64, hidden), nn.Tanh(), nn.Linear(hidden, 10))
    opt = torch.optim.Adam(net.parameters(), 0.02)
    X, Y = torch.tensor(Xtr), torch.tensor(ytr)
    for _ in range(epochs):
        opt.zero_grad()
        nn.functional.cross_entropy(net(X), Y).backward()
        opt.step()
    return net


def integrated_gradients(model, x: np.ndarray, baseline: np.ndarray, target: int, steps: int = 50) -> np.ndarray:
    """(x - baseline) times the average gradient of the target logit along the straight path (midpoint Riemann sum)."""
    x_t, b_t = torch.tensor(x, dtype=torch.float32), torch.tensor(baseline, dtype=torch.float32)
    alphas = (torch.arange(steps, dtype=torch.float32) + 0.5) / steps
    path = (b_t + alphas[:, None] * (x_t - b_t)).requires_grad_(True)
    model(path)[:, target].sum().backward()
    return ((x_t - b_t) * path.grad.mean(0)).numpy()


def logit(model, x: np.ndarray, target: int) -> float:
    with torch.no_grad():
        return float(model(torch.tensor(x, dtype=torch.float32)[None])[0, target])


def completeness_gap(model, x, baseline, target, steps: int) -> float:
    """|sum of attributions - (f(x) - f(baseline))|: zero for an exact path integral."""
    a = integrated_gradients(model, x, baseline, target, steps)
    return abs(float(a.sum()) - (logit(model, x, target) - logit(model, baseline, target)))


def grad_times_input(model, x: np.ndarray, target: int) -> np.ndarray:
    x_t = torch.tensor(x, dtype=torch.float32, requires_grad=True)
    model(x_t[None])[0, target].backward()
    return (x_t * x_t.grad).detach().numpy()


def blur_image(x: np.ndarray, size: int = 8) -> np.ndarray:
    """3x3 box blur of a flattened size x size image (edges use the pixels that exist)."""
    img = x.reshape(size, size)
    out = np.zeros_like(img)
    for i in range(size):
        for j in range(size):
            out[i, j] = img[max(0, i - 1):i + 2, max(0, j - 1):j + 2].mean()
    return out.ravel()


# ------------------------------------------------------------ counterfactual explanations
def make_loans(n: int = 3000, seed: int = 0):
    """Features: income (k), debt ratio, years employed, age. Approval is a logistic function of the first three;
    age is not used by the rule. Returns X (n x 4), y, and the names."""
    rng = np.random.default_rng(seed)
    income = np.clip(rng.normal(50, 15, n), 15, 120)
    debt = np.clip(rng.normal(0.35, 0.12, n), 0.0, 0.9)
    years = np.clip(rng.exponential(5, n), 0, 30)
    age = rng.integers(21, 70, n).astype(float)
    z = 0.08 * (income - 50) - 8.0 * (debt - 0.35) + 0.12 * (years - 5) - 0.3
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return np.c_[income, debt, years, age], y, ["income", "debt_ratio", "years_employed", "age"]


def counterfactual_l1(w: np.ndarray, b: float, x: np.ndarray, scale: np.ndarray, lower: np.ndarray, upper: np.ndarray,
                      mutable: np.ndarray, margin: float = 1e-3, max_iter: int = 10_000):
    """Smallest change (in scale-weighted L1 distance) that flips a linear model from rejected to accepted.

    Moves one mutable feature at a time, always the one with the largest gain in the score per unit of scaled change,
    never leaving [lower, upper]. Returns the new point, or None if no allowed change can flip the decision."""
    x = np.asarray(x, dtype=float).copy()
    step = 0.01 * scale
    for _ in range(max_iter):
        if w @ x + b > margin:
            return x
        best, best_gain = None, 0.0
        for j in np.flatnonzero(mutable):
            direction = np.sign(w[j])
            nxt = np.clip(x[j] + direction * step[j], lower[j], upper[j])
            moved = abs(nxt - x[j])
            gain = abs(w[j]) * scale[j] if moved > 0 else 0.0     # score gained per unit of scaled change
            if gain > best_gain + 1e-12:
                best, best_gain, best_val = j, gain, nxt
        if best is None:
            return None
        x[best] = best_val
    return None


def nearest_examples(hidden_train: np.ndarray, h: np.ndarray, k: int = 3) -> np.ndarray:
    """Indices of the k training rows whose hidden representation is closest (Euclidean) to h."""
    d = np.linalg.norm(hidden_train - h, axis=1)
    return np.argsort(d)[:k]
