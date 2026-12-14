import math

import pytest
import torch

from gru_char_lm import (GRUCharLM, StatefulBatcher, eval_nll_stream, eval_nll_windows, sample_text, temperature_probs,
                         train_gru)

torch.set_num_threads(1)


def test_stateful_batcher_continues_each_stream():
    ids = torch.arange(1000)
    b = StatefulBatcher(ids, batch=4, bptt=10)
    batches = list(b)
    assert len(batches) == len(b) == (999 // 4) // 10
    for (x0, y0), (x1, y1) in zip(batches[:-1], batches[1:]):
        assert torch.equal(x1[:, 0], y0[:, -1])                       # next batch row i starts where this one ended
        assert torch.equal(x1[:, 0], x0[:, -1] + 1)
    for x, y in batches:
        assert torch.equal(y, x + 1) and x.shape == (4, 10)           # y is x shifted by one
    streams = torch.cat([x for x, _ in batches], dim=1)
    assert torch.equal(streams[1], torch.arange(249, 249 + streams.shape[1]))     # stream 1 is a contiguous slice


def test_loss_at_initialisation_is_about_ln_v():
    torch.manual_seed(0)
    v = 62
    model = GRUCharLM(v, 16, 64)
    ids = torch.randint(0, v, (5000,))
    losses = train_gru(model, ids, stateful=True, steps=1, batch=16, bptt=32)
    assert abs(losses[0] - math.log(v)) < 0.15


def test_training_reduces_loss_and_both_modes_run():
    torch.manual_seed(0)
    ids = torch.tensor(([0, 1, 2, 3] * 500))                          # a deterministic cycle: very learnable
    for stateful in (False, True):
        m = GRUCharLM(4, 8, 16)
        losses = train_gru(m, ids, stateful, steps=80, batch=8, bptt=16)
        assert losses[-1] < 0.3 * losses[0]


def test_hidden_state_is_carried_and_detached():
    torch.manual_seed(0)
    m = GRUCharLM(5, 8, 16)
    x = torch.randint(0, 5, (2, 12))
    full, h_full = m(x)
    a, h = m(x[:, :6])
    b, h2 = m(x[:, 6:], h)
    assert torch.allclose(torch.cat([a, b], 1), full, atol=1e-6) and torch.allclose(h2, h_full, atol=1e-6)
    loss = m(x[:, 6:], h.detach())[0].sum()
    loss.backward()
    assert m.embed.weight.grad is not None
    # without detaching, the gradient of the second chunk reaches the first chunk's computation graph
    m.zero_grad()
    a, h = m(x[:, :6])
    m(x[:, 6:], h)[0].sum().backward(retain_graph=True)
    g_attached = m.embed.weight.grad.clone()
    m.zero_grad()
    a, h = m(x[:, :6])
    m(x[:, 6:], h.detach())[0].sum().backward()
    assert not torch.allclose(g_attached, m.embed.weight.grad)


def test_stream_and_window_evaluation_agree_for_one_window_and_differ_after():
    torch.manual_seed(0)
    m = GRUCharLM(6, 8, 16)
    ids = torch.randint(0, 6, (257,))
    assert abs(eval_nll_stream(m, ids, chunk=256) - eval_nll_windows(m, ids, window=256)) < 1e-5     # one window: same
    ids = torch.randint(0, 6, (1025,))
    assert abs(eval_nll_stream(m, ids, chunk=64) - eval_nll_windows(m, ids, window=64)) > 1e-6        # state carried differs


def test_temperature_probs():
    logits = torch.tensor([2.0, 1.0, 0.0])
    assert torch.allclose(temperature_probs(logits, 1.0), torch.softmax(logits, 0))
    assert temperature_probs(logits, 0.05)[0] > 0.999 and temperature_probs(logits, 100.0).std() < 0.01
    p1, p2 = temperature_probs(logits, 0.5), temperature_probs(logits, 2.0)
    assert p1[0] > p2[0] and p1[2] < p2[2]
    assert torch.allclose(temperature_probs(logits, 2.0), torch.softmax(logits / 2, 0))


def test_sampling_follows_the_model_and_is_reproducible():
    torch.manual_seed(0)
    ids = torch.tensor([0, 1, 2, 3] * 500)
    m = GRUCharLM(4, 8, 16)
    train_gru(m, ids, True, steps=150, batch=8, bptt=16)
    out = sample_text(m, [0, 1, 2], 40, temperature=0.2, seed=1)
    assert out[:3] == [0, 1, 2] and out == sample_text(m, [0, 1, 2], 40, temperature=0.2, seed=1)
    assert out[3:11] == [(3 + i) % 4 for i in range(8)]                 # a trained cycle model keeps counting
