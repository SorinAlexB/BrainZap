"""Forecasting with lagged windows: a least-squares AR model against an RNN, with and without a weekday factor.

The synthetic data are three related daily series (think log volume, returns, volatility) driven by one
AR(2) latent process plus a weekly pattern. The target is the next-day value of the first series.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


def make_series(n_days: int = 1400, seed: int = 0):
    """Returns the series (n_days, 3) and the day of week of each day (0-6)."""
    rng = np.random.default_rng(seed)
    z = np.zeros(n_days)
    for t in range(2, n_days):                                   # AR(2): stable, with mild oscillation
        z[t] = 0.6 * z[t - 1] - 0.3 * z[t - 2] + rng.normal(0, 1.0)
    dow = np.arange(n_days) % 7
    weekly = np.array([[1.5, 1.0, 0.5, 0.0, -0.5, -1.5, -1.0],    # one weekly profile per series
                       [0.3, 0.2, 0.0, 0.0, -0.1, -0.4, -0.2],
                       [-0.6, -0.4, 0.0, 0.2, 0.4, 0.5, 0.0]]).T
    load = np.array([1.0, 0.5, -0.4])
    X = z[:, None] * load[None, :] + weekly[dow] + rng.normal(0, [0.4, 0.3, 0.2], (n_days, 3))
    return X, dow


def make_windows(X: np.ndarray, dow: np.ndarray, L: int = 5):
    """Windows of L days of all series -> next-day value of series 0.

    Returns windows (n, L, 3), targets (n,), the previous-day value (n,) and the target's day of week (n,).
    """
    n = len(X) - L
    W = np.stack([X[i:i + L] for i in range(n)])
    return W, X[L:, 0], X[L - 1:-1, 0], dow[L:]


def day_onehot(dow: np.ndarray) -> np.ndarray:
    return np.eye(7)[dow]


def fit_ar(W, y, dow=None, ridge: float = 1e-8):
    """Least squares of y on the flattened lags (plus 7 day dummies if dow is given). Returns a predict function."""
    def design(W_, dow_):
        cols = [W_.reshape(len(W_), -1)]
        cols.append(day_onehot(dow_) if dow_ is not None else np.ones((len(W_), 1)))
        return np.hstack(cols)
    D = design(W, dow)
    beta = np.linalg.solve(D.T @ D + ridge * np.eye(D.shape[1]), D.T @ y)
    return lambda W_, dow_=None: design(W_, dow_) @ beta


class WindowRNN(nn.Module):
    """tanh RNN over the window, linear head on the last hidden state (plus optional day one-hot)."""

    def __init__(self, n_series: int = 3, hidden: int = 16, use_dow: bool = False, nonlinearity: str = "tanh"):
        super().__init__()
        self.rnn = nn.RNN(n_series, hidden, batch_first=True, nonlinearity=nonlinearity)
        self.head = nn.Linear(hidden + (7 if use_dow else 0), 1)
        self.use_dow = use_dow

    def forward(self, W, dow_onehot=None):
        _, h = self.rnn(W)
        h = h[0]
        if self.use_dow:
            h = torch.cat([h, dow_onehot], dim=1)
        return self.head(h).squeeze(1)


def train_rnn(W, y, dow=None, hidden: int = 8, epochs: int = 200, lr: float = 1e-2, weight_decay: float = 1e-2, seed: int = 0):
    """Full-batch Adam on standardized inputs. Returns a predict function on raw windows."""
    torch.manual_seed(seed)
    mu, sd = W.reshape(-1, W.shape[-1]).mean(0), W.reshape(-1, W.shape[-1]).std(0)
    ymu, ysd = y.mean(), y.std()
    net = WindowRNN(W.shape[-1], hidden, use_dow=dow is not None)
    Wt = torch.tensor((W - mu) / sd, dtype=torch.float32)
    yt = torch.tensor((y - ymu) / ysd, dtype=torch.float32)
    Dt = torch.tensor(day_onehot(dow), dtype=torch.float32) if dow is not None else None
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(epochs):
        loss = ((net(Wt, Dt) - yt) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()

    def predict(W_, dow_=None):
        with torch.no_grad():
            D_ = torch.tensor(day_onehot(dow_), dtype=torch.float32) if dow_ is not None else None
            out = net(torch.tensor((W_ - mu) / sd, dtype=torch.float32), D_).numpy()
        return out * ysd + ymu

    return predict


def r2(y, pred) -> float:
    return float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))
