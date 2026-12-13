import numpy as np
import pytest
import torch
from torch import nn

from rnn_stacks import manual_bilstm, manual_deep_rnn, sequence_shapes


@pytest.mark.parametrize("layers,nonlin", [(2, "tanh"), (3, "relu")])
def test_manual_deep_rnn_equals_nn_rnn(layers, nonlin):
    torch.manual_seed(0)
    rnn = nn.RNN(3, 5, num_layers=layers, nonlinearity=nonlin, batch_first=True).double()
    x = torch.randn(4, 6, 3, dtype=torch.double)
    out, h_n = rnn(x)
    m_out, m_h = manual_deep_rnn(x, rnn)
    assert torch.allclose(out, m_out, atol=1e-6) and torch.allclose(h_n, m_h, atol=1e-6)


def test_manual_bilstm_equals_nn_lstm_bidirectional():
    torch.manual_seed(1)
    lstm = nn.LSTM(3, 5, batch_first=True, bidirectional=True).double()
    x = torch.randn(4, 7, 3, dtype=torch.double)
    out, (h_n, _) = lstm(x)
    mine = manual_bilstm(x, lstm)
    assert mine.shape == (4, 7, 10) and torch.allclose(out, mine, atol=1e-6)
    assert torch.allclose(h_n[0], out[:, -1, :5], atol=1e-6)         # forward final state is the last position
    assert torch.allclose(h_n[1], out[:, 0, 5:], atol=1e-6)          # backward final state is the FIRST position


def test_bidirectional_sees_the_future_unidirectional_does_not():
    torch.manual_seed(2)
    x = torch.randn(2, 6, 3)
    x2 = x.clone()
    x2[:, 5] += 1.0
    for bidir, leaks in [(False, False), (True, True)]:
        lstm = nn.LSTM(3, 4, batch_first=True, bidirectional=bidir)
        a, b = lstm(x)[0], lstm(x2)[0]
        assert bool((a[:, :5] - b[:, :5]).abs().max() > 1e-6) == leaks


def test_sequence_shapes():
    s = sequence_shapes(batch=4, t_in=7, t_out=5, d=3, hidden=6, vocab=11)
    assert s["seq-to-seq"] == (4, 7, 6) and s["seq-to-vector"] == (4, 6)
    assert s["vector-to-seq"] == (4, 5, 11) and s["encoder-decoder"] == (4, 5, 11)
