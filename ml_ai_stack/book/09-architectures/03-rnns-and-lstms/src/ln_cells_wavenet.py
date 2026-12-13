"""Layer-normalized LSTM cells and WaveNet-style causal dilated convolutions (chapter 9.3)."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class LNLSTMCell(nn.Module):
    """LSTM cell with layer normalization of the gate pre-activations (Ba, Kiros and Hinton 2016).

    The input and recurrent contributions are normalized separately, each gate over its own H units,
    with a learned gain and bias per gate unit; the cell state is normalized before the output tanh:
        a = LN(W_x x) + LN(W_h h) ,  i, f, g, o from a,  c' = f c + i g,  h' = o tanh(LN(c')).
    With layer_norm=False it is an ordinary LSTM cell with the same parameterization (weights without bias,
    then one bias), so the two can be compared fairly.
    """

    def __init__(self, input_size: int, hidden: int, layer_norm: bool = True, forget_bias: float = 1.0) -> None:
        super().__init__()
        self.hidden, self.layer_norm = hidden, layer_norm
        self.ih = nn.Linear(input_size, 4 * hidden, bias=False)
        self.hh = nn.Linear(hidden, 4 * hidden, bias=False)
        self.bias = nn.Parameter(torch.zeros(4 * hidden))
        with torch.no_grad():
            self.bias[hidden:2 * hidden].fill_(forget_bias)
        if layer_norm:
            self.g_ih, self.g_hh = nn.Parameter(torch.ones(4, hidden)), nn.Parameter(torch.ones(4, hidden))
            self.ln_c = nn.LayerNorm(hidden)

    def _ln(self, a: torch.Tensor, gain: torch.Tensor) -> torch.Tensor:
        a = a.view(-1, 4, self.hidden)
        return (F.layer_norm(a, (self.hidden,)) * gain).reshape(-1, 4 * self.hidden)

    def forward(self, x: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor]):
        h, c = state
        a_x, a_h = self.ih(x), self.hh(h)
        if self.layer_norm:
            a_x, a_h = self._ln(a_x, self.g_ih), self._ln(a_h, self.g_hh)
        i, f, g, o = (a_x + a_h + self.bias).chunk(4, dim=1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(self.ln_c(c) if self.layer_norm else c)
        return h, c


def run_cell(cell: LNLSTMCell, x: torch.Tensor) -> torch.Tensor:
    """Unroll a cell over x (B, T, D); returns all hidden states (B, T, H)."""
    B, T, _ = x.shape
    h = c = torch.zeros(B, cell.hidden, dtype=x.dtype)
    outs = []
    for t in range(T):
        h, c = cell(x[:, t], (h, c))
        outs.append(h)
    return torch.stack(outs, dim=1)


def gradient_norms_over_time(cell: LNLSTMCell, T: int = 200, d: int = 8, seed: int = 0) -> torch.Tensor:
    """For a random input sequence, the norm of d(sum of the last hidden state)/d x_t for every step t (shape (T,))."""
    torch.manual_seed(seed)
    x = torch.randn(1, T, d, requires_grad=True)
    run_cell(cell, x)[0, -1].sum().backward()
    return x.grad[0].norm(dim=1)


# ---------------------------------------------------------------- WaveNet-style causal convolutions

class CausalConv1d(nn.Module):
    """1D convolution that sees only the present and the past: pad (k - 1) * dilation zeros on the LEFT."""

    def __init__(self, c_in: int, c_out: int, kernel: int = 2, dilation: int = 1) -> None:
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(c_in, c_out, kernel, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:        # (B, C, T) -> (B, C_out, T)
        return self.conv(F.pad(x, (self.pad, 0)))


def receptive_field(kernel: int, dilations: list[int]) -> int:
    """1 + sum over layers of (kernel - 1) * dilation."""
    return 1 + sum((kernel - 1) * d for d in dilations)


class WaveNet(nn.Module):
    """A stack of causal convolutions with dilations 1, 2, 4, ..., 2^(L-1) and residual connections.

    With kernel 2 the receptive field is 2^L: one output position depends on exactly the last 2^L inputs.
    Input (B, T, C_in) -> output (B, T, channels); position t uses inputs t - 2^L + 1 .. t only.
    """

    def __init__(self, c_in: int, channels: int = 32, n_layers: int = 4, kernel: int = 2, activation=torch.relu) -> None:
        super().__init__()
        self.act = activation
        self.dilations = [2 ** i for i in range(n_layers)]
        self.inp = nn.Conv1d(c_in, channels, 1)
        self.layers = nn.ModuleList([CausalConv1d(channels, channels, kernel, d) for d in self.dilations])
        self.kernel = kernel

    @property
    def receptive_field(self) -> int:
        return receptive_field(self.kernel, self.dilations)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x.transpose(1, 2))
        for layer in self.layers:
            h = h + self.act(layer(h))
        return h.transpose(1, 2)


class WaveNetClassifier(nn.Module):
    """Tokens (B, T) -> embed -> WaveNet -> classify from the last position."""

    def __init__(self, n_layers: int, n_tokens: int = 8, channels: int = 32) -> None:
        super().__init__()
        self.embed = nn.Embedding(n_tokens, channels)
        self.net = WaveNet(channels, channels, n_layers)
        self.head = nn.Linear(channels, n_tokens)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        return self.head(self.net(self.embed(seq))[:, -1])


def train_wavenet_memory(n_layers: int, length: int, steps: int = 600, batch: int = 64, lr: float = 3e-3, seed: int = 0):
    """The first-token memory task of Step 6 with a WaveNet; returns (model, accuracy on 1,000 new sequences)."""
    from sequence_memory import first_token_batch

    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = WaveNetClassifier(n_layers)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        seq, y = first_token_batch(batch, length, generator=gen)
        loss = F.cross_entropy(model(seq), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    seq, y = first_token_batch(1000, length, generator=torch.Generator().manual_seed(seed + 1))
    with torch.no_grad():
        return model, (model(seq).argmax(1) == y).float().mean().item()


class WaveNetWindow(nn.Module):
    """WaveNet over a window of the three series, linear head on the last position: (B, L, 3) -> (B,)."""

    def __init__(self, n_series: int = 3, channels: int = 16, n_layers: int = 3, use_dow: bool = False) -> None:
        super().__init__()
        self.net = WaveNet(n_series, channels, n_layers)
        self.head = nn.Linear(channels + (7 if use_dow else 0), 1)
        self.use_dow = use_dow

    def forward(self, W, dow_onehot=None):
        h = self.net(W)[:, -1]
        if self.use_dow:
            h = torch.cat([h, dow_onehot], dim=1)
        return self.head(h).squeeze(1)


def train_wavenet_forecaster(W, y, dow=None, channels: int = 16, n_layers: int = 3, epochs: int = 200, lr: float = 1e-2,
                             weight_decay: float = 1e-2, seed: int = 0):
    """Full-batch Adam on standardized windows, like series_forecasting.train_rnn but with a WaveNet.
    Returns a predict function on raw windows (and day of week, if used)."""
    import numpy as np
    from series_forecasting import day_onehot

    torch.manual_seed(seed)
    mu, sd = W.reshape(-1, W.shape[-1]).mean(0), W.reshape(-1, W.shape[-1]).std(0)
    ymu, ysd = y.mean(), y.std()
    net = WaveNetWindow(W.shape[-1], channels, n_layers, use_dow=dow is not None)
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
