"""Multi-step forecasting three ways on the series of Step 8: recursive, direct multi-output, and seq2seq
(chapter 9.3). All use windows of the three daily series and predict the next H days of series 0."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


def make_direct_data(X: np.ndarray, L: int, H: int):
    """Windows of L days of all series -> the next H values of series 0.

    Returns inputs (n, L, S) and targets (n, H), n = len(X) - L - H + 1; target[i, h] = X[i + L + h, 0].
    """
    n = len(X) - L - H + 1
    W = np.stack([X[i:i + L] for i in range(n)])
    Y = np.stack([X[i + L:i + L + H, 0] for i in range(n)])
    return W, Y


def make_seq2seq_data(X: np.ndarray, T: int, H: int, stride: int = 1):
    """Sequence-to-sequence examples: input days 0..T-1, and at EVERY position t the target is the next H values
    of series 0, so Y[n, t, h] = X[start_n + t + 1 + h, 0], shape (N, T, H).

    Each example uses T + H days of data, so every position has a full target vector.
    """
    starts = np.arange(0, len(X) - T - H + 1, stride)
    inputs = np.stack([X[s:s + T] for s in starts])
    targets = np.stack([[X[s + t + 1:s + t + 1 + H, 0] for t in range(T)] for s in starts])
    return inputs, targets, starts


class Seq2SeqForecaster(nn.Module):
    """RNN over the sequence with a linear head applied at every position: (B, T, S) -> (B, T, H)."""

    def __init__(self, n_series: int, hidden: int, horizon: int, cell: str = "gru"):
        super().__init__()
        self.rnn = (nn.GRU if cell == "gru" else nn.RNN)(n_series, hidden, batch_first=True)
        self.head = nn.Linear(hidden, horizon)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out)


class DirectForecaster(nn.Module):
    """RNN over a window; a linear head on the last state gives all H values at once: (B, L, S) -> (B, H)."""

    def __init__(self, n_series: int, hidden: int, horizon: int, cell: str = "gru"):
        super().__init__()
        self.rnn = (nn.GRU if cell == "gru" else nn.RNN)(n_series, hidden, batch_first=True)
        self.head = nn.Linear(hidden, horizon)

    def forward(self, x):
        _, h = self.rnn(x)
        return self.head(h[0])


def recursive_forecast(one_step, window: torch.Tensor, H: int) -> torch.Tensor:
    """Feed a one-step model its own predictions: `one_step(window) -> (B, S)` is the next day of every series.
    Appends each prediction to the window (dropping the oldest day) and returns series 0 over H steps, (B, H)."""
    w = window.clone()
    outs = []
    for _ in range(H):
        nxt = one_step(w)
        outs.append(nxt[:, 0])
        w = torch.cat([w[:, 1:], nxt[:, None, :]], dim=1)
    return torch.stack(outs, dim=1)


def _fit(net, X, Y, epochs: int, lr: float, seed: int, batch: int = 128):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    n = len(X)
    for _ in range(epochs):
        for idx in torch.randperm(n).split(batch):
            opt.zero_grad()
            ((net(X[idx]) - Y[idx]) ** 2).mean().backward()
            opt.step()
    net.eval()
    return net


def _standardizer(X_train: np.ndarray):
    mu, sd = X_train.mean(0), X_train.std(0)
    return mu, sd


def forecast_all(X: np.ndarray, cut: int, L: int = 14, H: int = 7, hidden: int = 16, epochs: int = 40, seed: int = 0,
                 lr: float = 5e-3):
    """Train the three forecasters on days [0, cut) and forecast H days ahead from every origin in the test part.

    Test origin o means: the inputs are the L days ending at day o (inclusive), the targets are days o+1..o+H of series 0.
    Returns (origins, truth (n, H), {"recursive": (n, H), "direct": (n, H), "seq2seq": (n, H)}), in original units.
    """
    mu, sd = _standardizer(X[:cut])
    Z = (X - mu) / sd
    S = X.shape[1]
    t = lambda a: torch.tensor(a, dtype=torch.float32)

    # one-step model that predicts all S series (needed to feed predictions back)
    Wtr = np.stack([Z[i:i + L] for i in range(cut - L)])
    nxt = np.stack([Z[i + L] for i in range(cut - L)])
    class OneStep(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn, self.head = nn.GRU(S, hidden, batch_first=True), nn.Linear(hidden, S)

        def forward(self, x):
            return self.head(self.rnn(x)[1][0])
    one = _fit(OneStep(), t(Wtr), t(nxt), epochs, lr, seed)

    Wd, Yd = make_direct_data(Z[:cut], L, H)
    direct = _fit(DirectForecaster(S, hidden, H), t(Wd), t(Yd), epochs, lr, seed)

    T = 30
    Xs, Ys, _ = make_seq2seq_data(Z[:cut], T, H, stride=1)
    s2s = _fit(Seq2SeqForecaster(S, hidden, H), t(Xs), t(Ys), epochs, lr, seed)

    origins = np.arange(cut - 1, len(X) - H)
    truth = np.stack([X[o + 1:o + 1 + H, 0] for o in origins])
    back = lambda a: a * sd[0] + mu[0]
    with torch.no_grad():
        win = t(np.stack([Z[o - L + 1:o + 1] for o in origins]))
        pred_direct = back(direct(win).numpy())
        # recursive: predict all series one step, append, drop the oldest day, repeat H times
        pred_rec = back(recursive_forecast(one, win, H).numpy())
        # seq2seq: run over the T days ending at the origin and read the LAST position
        full = t(np.stack([Z[o - T + 1:o + 1] for o in origins]))
        pred_s2s = back(s2s(full)[:, -1, :].numpy())
    return origins, truth, {"recursive": pred_rec, "direct": pred_direct, "seq2seq": pred_s2s}


def sarima_forecasts(series: np.ndarray, cut: int, H: int, order=(2, 0, 0), seasonal_order=(1, 0, 0, 7)):
    """H-step forecasts of one series from every test origin with a SARIMAX fitted once on days [0, cut).

    The model is then applied to the whole series; a dynamic prediction starting at day o + 1 uses the data up to
    day o and its own forecasts afterwards, i.e. a true H-step-ahead forecast from origin o.
    """
    import warnings

    from statsmodels.tsa.statespace.sarimax import SARIMAX

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = SARIMAX(series[:cut], order=order, seasonal_order=seasonal_order).fit(disp=False)
        full = SARIMAX(series, order=order, seasonal_order=seasonal_order).smooth(res.params)
        origins = np.arange(cut - 1, len(series) - H)
        out = np.stack([full.get_prediction(start=o + 1, end=o + H, dynamic=0).predicted_mean for o in origins])
    return out


def mae_per_horizon(truth: np.ndarray, pred: np.ndarray) -> np.ndarray:
    return np.abs(truth - pred).mean(axis=0)
