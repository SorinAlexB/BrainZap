import numpy as np
import pytest
import torch
from torch import nn

from ln_cells_wavenet import (CausalConv1d, LNLSTMCell, WaveNet, WaveNetClassifier, gradient_norms_over_time,
                              receptive_field, run_cell, train_wavenet_memory)


def test_plain_cell_equals_nn_lstmcell():
    torch.manual_seed(0)
    mine = LNLSTMCell(5, 7, layer_norm=False, forget_bias=0.5)
    ref = nn.LSTMCell(5, 7)
    with torch.no_grad():
        ref.weight_ih.copy_(mine.ih.weight)
        ref.weight_hh.copy_(mine.hh.weight)
        ref.bias_ih.copy_(mine.bias)
        ref.bias_hh.zero_()
    x, h, c = torch.randn(3, 5), torch.randn(3, 7), torch.randn(3, 7)
    h1, c1 = mine(x, (h, c))
    h2, c2 = ref(x, (h, c))
    assert torch.allclose(h1, h2, atol=1e-6) and torch.allclose(c1, c2, atol=1e-6)


def test_layer_norm_gates_are_normalized_per_gate():
    cell = LNLSTMCell(5, 16, layer_norm=True)
    a = torch.randn(4, 64) * 7 + 3
    n = cell._ln(a, torch.ones(4, 16)).view(4, 4, 16)
    assert torch.allclose(n.mean(-1), torch.zeros(4, 4), atol=1e-5)
    assert torch.allclose(n.var(-1, unbiased=False), torch.ones(4, 4), atol=1e-3)


def test_layer_norm_keeps_early_gradients_alive():
    torch.manual_seed(0)
    plain = gradient_norms_over_time(LNLSTMCell(8, 32, layer_norm=False), T=200)
    torch.manual_seed(0)
    ln = gradient_norms_over_time(LNLSTMCell(8, 32, layer_norm=True), T=200)
    assert plain[0] < 1e-10 < 1e-2 < ln[0]


def test_causal_conv_is_left_padded_only():
    torch.manual_seed(0)
    conv = CausalConv1d(2, 3, kernel=3, dilation=2)
    x = torch.randn(1, 2, 20)
    x2 = x.clone()
    x2[:, :, 12:] += 5.0
    assert torch.equal(conv(x)[:, :, :12], conv(x2)[:, :, :12])           # the future never reaches the past
    assert conv(x).shape == (1, 3, 20)
    assert not torch.equal(conv(x)[:, :, 12], conv(x2)[:, :, 12])


@pytest.mark.parametrize("layers,kernel", [(3, 2), (5, 2), (4, 3)])
def test_receptive_field_formula_by_impulse_response(layers, kernel):
    torch.manual_seed(0)
    net = WaveNet(2, 4, n_layers=layers, kernel=kernel, activation=lambda z: z)   # linear: no dead units hide a path
    T, t0 = 80, 70
    x = torch.randn(1, T, 2, requires_grad=True)
    net(x)[0, t0].sum().backward()
    used = (x.grad[0].abs().sum(1) > 0).nonzero().flatten()
    assert len(used) == net.receptive_field == receptive_field(kernel, net.dilations)
    assert used.max().item() == t0 and used.min().item() == t0 - net.receptive_field + 1
    if kernel == 2:
        assert net.receptive_field == 2 ** layers


def test_wavenet_memory_task_depends_on_receptive_field():
    _, ok = train_wavenet_memory(3, 8, steps=800)
    _, out_of_range = train_wavenet_memory(3, 16, steps=400)
    assert ok > 0.9 and out_of_range < 0.25
