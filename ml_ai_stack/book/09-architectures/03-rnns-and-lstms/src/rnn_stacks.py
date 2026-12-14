"""Deep and bidirectional recurrent networks built by hand from cells, checked against nn.RNN / nn.LSTM (chapter 9.3),
and the four tensor layouts of sequence models."""
from __future__ import annotations

import torch
from torch import nn


def manual_deep_rnn(x: torch.Tensor, rnn: nn.RNN) -> tuple[torch.Tensor, torch.Tensor]:
    """Run a stack of `rnn.num_layers` nn.RNNCell layers whose weights are copied from `rnn` (batch_first input).

    Layer l reads the whole output sequence of layer l - 1 (layer 0 reads x). Returns (outputs of the top layer
    (B, T, H), final hidden state of every layer (L, B, H)), the same two things nn.RNN returns.
    """
    B, T, _ = x.shape
    seq, finals = x, []
    for l in range(rnn.num_layers):
        cell = nn.RNNCell(seq.shape[-1], rnn.hidden_size, nonlinearity=rnn.nonlinearity).to(x.dtype)
        with torch.no_grad():
            cell.weight_ih.copy_(getattr(rnn, f"weight_ih_l{l}"))
            cell.weight_hh.copy_(getattr(rnn, f"weight_hh_l{l}"))
            cell.bias_ih.copy_(getattr(rnn, f"bias_ih_l{l}"))
            cell.bias_hh.copy_(getattr(rnn, f"bias_hh_l{l}"))
        h = torch.zeros(B, rnn.hidden_size, dtype=x.dtype)
        outs = []
        for t in range(T):
            h = cell(seq[:, t], h)
            outs.append(h)
        seq = torch.stack(outs, dim=1)
        finals.append(h)
    return seq, torch.stack(finals)


def _lstm_cell_from(lstm: nn.LSTM, suffix: str, input_size: int) -> nn.LSTMCell:
    cell = nn.LSTMCell(input_size, lstm.hidden_size).to(next(lstm.parameters()).dtype)
    with torch.no_grad():
        cell.weight_ih.copy_(getattr(lstm, f"weight_ih_l0{suffix}"))
        cell.weight_hh.copy_(getattr(lstm, f"weight_hh_l0{suffix}"))
        cell.bias_ih.copy_(getattr(lstm, f"bias_ih_l0{suffix}"))
        cell.bias_hh.copy_(getattr(lstm, f"bias_hh_l0{suffix}"))
    return cell


def manual_bilstm(x: torch.Tensor, lstm: nn.LSTM) -> torch.Tensor:
    """A one-layer bidirectional LSTM from two LSTMCells with weights copied from `lstm` (batch_first input).

    The forward direction reads t = 0..T-1. The backward direction reads the sequence reversed in time, and its
    outputs are flipped back so that position t holds the state that has seen x[t], ..., x[T-1]. The two are
    concatenated feature-wise: output (B, T, 2H).
    """
    B, T, D = x.shape
    H = lstm.hidden_size
    fwd, bwd = _lstm_cell_from(lstm, "", D), _lstm_cell_from(lstm, "_reverse", D)

    def run(cell, seq):
        h = torch.zeros(B, H, dtype=x.dtype)
        c = torch.zeros(B, H, dtype=x.dtype)
        outs = []
        for t in range(seq.shape[1]):
            h, c = cell(seq[:, t], (h, c))
            outs.append(h)
        return torch.stack(outs, dim=1)

    out_f = run(fwd, x)
    out_b = run(bwd, x.flip(1)).flip(1)
    return torch.cat([out_f, out_b], dim=-1)


def sequence_shapes(batch: int = 4, t_in: int = 7, t_out: int = 5, d: int = 3, hidden: int = 6, vocab: int = 11) -> dict:
    """Run the four layouts of sequence models with real modules and return the tensor shapes at the interfaces.

    seq-to-seq:     (B, T, D)    -> (B, T, H)        one output per input step (tagging, forecasting every step)
    seq-to-vector:  (B, T, D)    -> (B, H)           the last hidden state summarizes the sequence (classification)
    vector-to-seq:  (B, D)       -> (B, T_out, V)    the vector is fed at every output step (captioning)
    encoder-decoder (B, T_in, D) -> (B, T_out, V)    encode to a state, decode a different-length sequence
    """
    torch.manual_seed(0)
    x = torch.randn(batch, t_in, d)
    rnn = nn.GRU(d, hidden, batch_first=True)
    out, h_n = rnn(x)
    shapes = {"input": tuple(x.shape), "seq-to-seq": tuple(out.shape), "seq-to-vector": tuple(h_n[-1].shape)}

    vec = torch.randn(batch, d)
    dec = nn.GRU(d, hidden, batch_first=True)
    head = nn.Linear(hidden, vocab)
    repeated = vec[:, None, :].expand(-1, t_out, -1)          # the same vector at every output step
    shapes["vector-to-seq"] = tuple(head(dec(repeated)[0]).shape)

    enc = nn.GRU(d, hidden, batch_first=True)
    dec2 = nn.GRU(vocab, hidden, batch_first=True)
    _, state = enc(x)                                          # (1, B, H): the encoder's summary
    y_prev = torch.zeros(batch, t_out, vocab)                  # previous output tokens, one-hot
    dec_out, _ = dec2(y_prev, state)                           # the decoder starts from the encoder's state
    shapes["encoder-decoder"] = tuple(head(dec_out).shape)
    return shapes
