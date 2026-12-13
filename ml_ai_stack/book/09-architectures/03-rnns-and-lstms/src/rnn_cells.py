"""Recurrent cells in NumPy (RNN, LSTM, GRU) with PyTorch's weight layout, and BPTT for the RNN.

Conventions (same as torch.nn.RNNCell / LSTMCell / GRUCell):
  x has shape (batch, input_size), h and c have shape (batch, hidden_size),
  W_ih has shape (G * hidden, input), W_hh has shape (G * hidden, hidden), biases (G * hidden,),
  where G = 1 for the RNN, 4 for the LSTM (gates i, f, g, o) and 3 for the GRU (gates r, z, n).
"""
from __future__ import annotations

import numpy as np


def sigmoid(a: np.ndarray) -> np.ndarray:
    """Logistic function 1 / (1 + exp(-a)), computed without overflow."""
    out = np.empty_like(a, dtype=float)
    pos = a >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-a[pos]))
    e = np.exp(a[~pos])
    out[~pos] = e / (1.0 + e)
    return out


def rnn_cell(x, h, W_ih, W_hh, b_ih, b_hh):
    """Elman RNN step: h' = tanh(x W_ih^T + b_ih + h W_hh^T + b_hh)."""
    return np.tanh(x @ W_ih.T + b_ih + h @ W_hh.T + b_hh)


def lstm_cell(x, h, c, W_ih, W_hh, b_ih, b_hh):
    """LSTM step. Returns (h', c').

    i, f, o = sigmoid(...) are the input, forget and output gates; g = tanh(...) is the
    candidate. c' = f * c + i * g and h' = o * tanh(c').
    """
    a = x @ W_ih.T + b_ih + h @ W_hh.T + b_hh
    i, f, g, o = np.split(a, 4, axis=1)
    i, f, g, o = sigmoid(i), sigmoid(f), np.tanh(g), sigmoid(o)
    c_new = f * c + i * g
    return o * np.tanh(c_new), c_new


def gru_cell(x, h, W_ih, W_hh, b_ih, b_hh):
    """GRU step in PyTorch's form.

    r = sigmoid(x W_ir^T + b_ir + h W_hr^T + b_hr)        reset gate
    z = sigmoid(x W_iz^T + b_iz + h W_hz^T + b_hz)        update gate
    n = tanh(x W_in^T + b_in + r * (h W_hn^T + b_hn))     candidate
    h' = (1 - z) * n + z * h
    """
    gi = x @ W_ih.T + b_ih
    gh = h @ W_hh.T + b_hh
    i_r, i_z, i_n = np.split(gi, 3, axis=1)
    h_r, h_z, h_n = np.split(gh, 3, axis=1)
    r = sigmoid(i_r + h_r)
    z = sigmoid(i_z + h_z)
    n = np.tanh(i_n + r * h_n)
    return (1.0 - z) * n + z * h


def run_rnn(xs, h0, W_ih, W_hh, b_ih, b_hh):
    """Apply rnn_cell over xs of shape (T, batch, input). Returns all hidden states (T, batch, hidden)."""
    hs, h = [], h0
    for x in xs:
        h = rnn_cell(x, h, W_ih, W_hh, b_ih, b_hh)
        hs.append(h)
    return np.stack(hs)


def run_lstm(xs, h0, c0, W_ih, W_hh, b_ih, b_hh):
    """Apply lstm_cell over xs of shape (T, batch, input). Returns (all h, last c)."""
    hs, h, c = [], h0, c0
    for x in xs:
        h, c = lstm_cell(x, h, c, W_ih, W_hh, b_ih, b_hh)
        hs.append(h)
    return np.stack(hs), c


def rnn_bptt(xs, h0, W_ih, W_hh, b_ih, b_hh, grad_hs):
    """Backpropagation through time for run_rnn.

    The loss is any L whose gradient with respect to the hidden states is grad_hs
    (shape (T, batch, hidden)), e.g. L = sum_t <h_t, grad_hs[t]>. Returns a dict of
    gradients for W_ih, W_hh, b_ih, b_hh and h0.
    """
    hs = run_rnn(xs, h0, W_ih, W_hh, b_ih, b_hh)
    grads = {k: np.zeros_like(v) for k, v in
             dict(W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh).items()}
    dh_next = np.zeros_like(h0)                      # gradient arriving from step t + 1
    for t in reversed(range(len(xs))):
        dh = grad_hs[t] + dh_next                    # total gradient on h_t
        da = dh * (1.0 - hs[t] ** 2)                 # through tanh: d tanh(a) = 1 - tanh(a)^2
        h_prev = hs[t - 1] if t > 0 else h0
        grads["W_ih"] += da.T @ xs[t]
        grads["W_hh"] += da.T @ h_prev
        grads["b_ih"] += da.sum(0)
        grads["b_hh"] += da.sum(0)
        dh_next = da @ W_hh                          # to h_{t-1}
    grads["h0"] = dh_next
    return grads
