import numpy as np
import pytest
import torch
from torch import nn

from rnn_cells import gru_cell, lstm_cell, rnn_bptt, rnn_cell, run_lstm, run_rnn, sigmoid
from rnn_solutions import (bidirectional_rnn, clip_by_global_norm, linear_rnn_jacobian_norms,
                           lstm_cell_state_jacobian, recurrent_params)
from sequence_memory import gradient_to_first_input, train_memory_task

I, H, B, T = 5, 7, 3, 6


def weights(cell):
    """The four weight tensors of a torch cell or single-layer recurrent module, as NumPy."""
    sfx = "_l0" if isinstance(cell, nn.RNNBase) else ""
    return [getattr(cell, n + sfx).detach().numpy() for n in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")]


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    return rng.normal(size=(T, B, I)), rng.normal(size=(B, H)), rng.normal(size=(B, H))


def test_sigmoid_is_stable_and_correct():
    a = np.array([-1000.0, -5.0, 0.0, 3.0, 1000.0])
    np.testing.assert_allclose(sigmoid(a), torch.sigmoid(torch.tensor(a)).numpy())


def test_rnn_cell_matches_torch(data):
    xs, h, _ = data
    cell = nn.RNNCell(I, H).double()
    ref = cell(torch.tensor(xs[0]), torch.tensor(h)).detach().numpy()
    np.testing.assert_allclose(rnn_cell(xs[0], h, *weights(cell)), ref, atol=1e-12)


def test_lstm_cell_matches_torch(data):
    xs, h, c = data
    cell = nn.LSTMCell(I, H).double()
    h_ref, c_ref = cell(torch.tensor(xs[0]), (torch.tensor(h), torch.tensor(c)))
    h_new, c_new = lstm_cell(xs[0], h, c, *weights(cell))
    np.testing.assert_allclose(h_new, h_ref.detach().numpy(), atol=1e-12)
    np.testing.assert_allclose(c_new, c_ref.detach().numpy(), atol=1e-12)


def test_gru_cell_matches_torch(data):
    xs, h, _ = data
    cell = nn.GRUCell(I, H).double()
    ref = cell(torch.tensor(xs[0]), torch.tensor(h)).detach().numpy()
    np.testing.assert_allclose(gru_cell(xs[0], h, *weights(cell)), ref, atol=1e-12)


def test_full_sequences_match_torch_layers(data):
    xs, h, c = data
    rnn = nn.RNN(I, H).double()
    out, _ = rnn(torch.tensor(xs), torch.tensor(h)[None])
    np.testing.assert_allclose(run_rnn(xs, h, *weights(rnn)), out.detach().numpy(), atol=1e-12)
    lstm = nn.LSTM(I, H).double()
    out, (_, c_last) = lstm(torch.tensor(xs), (torch.tensor(h)[None], torch.tensor(c)[None]))
    hs, c_ours = run_lstm(xs, h, c, *weights(lstm))
    np.testing.assert_allclose(hs, out.detach().numpy(), atol=1e-12)
    np.testing.assert_allclose(c_ours, c_last[0].detach().numpy(), atol=1e-12)


def test_bptt_matches_autograd(data):
    xs, h, _ = data
    rnn = nn.RNN(I, H).double()
    g = np.random.default_rng(1).normal(size=(T, B, H))
    h0 = torch.tensor(h, requires_grad=True)
    out, _ = rnn(torch.tensor(xs), h0[None])
    (out * torch.tensor(g)).sum().backward()
    ours = rnn_bptt(xs, h, *weights(rnn), grad_hs=g)
    for name in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
        np.testing.assert_allclose(ours[name.replace("weight", "W").replace("bias", "b")],
                                   getattr(rnn, name + "_l0").grad.numpy(), atol=1e-10)
    np.testing.assert_allclose(ours["h0"], h0.grad.numpy(), atol=1e-10)


def test_gradient_to_first_input_vanishes_fastest_for_rnn():
    rnn = [gradient_to_first_input("rnn", t) for t in (1, 10, 30)]
    assert rnn[0] > rnn[1] > rnn[2] and rnn[2] < 1e-6
    assert gradient_to_first_input("lstm", 30, forget_bias=2.0) > 1e3 * gradient_to_first_input("lstm", 30)


def test_short_memory_task_is_learned():
    _, acc = train_memory_task("rnn", length=5, steps=300)
    assert acc > 0.95


# ---- exercise solutions -------------------------------------------------------------------

@pytest.mark.parametrize("kind,cls", [("rnn", nn.RNN), ("gru", nn.GRU), ("lstm", nn.LSTM)])
def test_recurrent_params(kind, cls):
    assert recurrent_params(kind, 10, 20) == sum(p.numel() for p in cls(10, 20).parameters())


def test_cell_state_jacobian_is_diag_forget_gate(data):
    xs, h, c = data
    cell = nn.LSTMCell(I, H).double()
    jac, f = lstm_cell_state_jacobian(xs[0][:1], h[:1], c[:1], *weights(cell))
    np.testing.assert_allclose(jac, np.diag(f), atol=1e-12)


def test_bidirectional_matches_torch(data):
    xs, h, _ = data
    rnn = nn.RNN(I, H, bidirectional=True).double()
    h0 = torch.tensor(np.stack([h, -h]))
    out, _ = rnn(torch.tensor(xs), h0)
    fwd = [getattr(rnn, n + "_l0").detach().numpy() for n in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")]
    bwd = [getattr(rnn, n + "_l0_reverse").detach().numpy() for n in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")]
    np.testing.assert_allclose(bidirectional_rnn(xs, h, -h, fwd, bwd), out.detach().numpy(), atol=1e-12)


def test_clip_by_global_norm_matches_torch():
    rng = np.random.default_rng(2)
    grads = [rng.normal(size=(3, 4)) * 5, rng.normal(size=7) * 5]
    params = [torch.zeros(g.shape, dtype=torch.float64, requires_grad=True) for g in grads]
    for p, g in zip(params, grads):
        p.grad = torch.tensor(g)
    total_ref = nn.utils.clip_grad_norm_(params, 1.0)
    clipped, total = clip_by_global_norm(grads, 1.0)
    assert total == pytest.approx(total_ref.item())
    for p, g in zip(params, clipped):
        np.testing.assert_allclose(g, p.grad.numpy(), atol=1e-12)
    small, _ = clip_by_global_norm([np.ones(2) * 0.1], 1.0)
    np.testing.assert_allclose(small[0], np.ones(2) * 0.1)


def test_linear_rnn_norms_follow_spectral_radius():
    rng = np.random.default_rng(3)
    A = rng.normal(size=(6, 6))
    S = (A + A.T) / 2
    for rho in (0.9, 1.1):
        W = S / np.abs(np.linalg.eigvalsh(S)).max() * rho     # symmetric: norm of W^t is rho^t exactly
        norms = linear_rnn_jacobian_norms(W, 20)
        np.testing.assert_allclose(norms, rho ** np.arange(1, 21), rtol=1e-9)
