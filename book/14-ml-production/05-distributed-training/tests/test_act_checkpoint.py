import math

import pytest
import torch

from act_checkpoint import Stack, best_segments, count_saved, grads, peak_estimate, saved_after_forward, stored_units


def _pair(n=8, segments=3):
    torch.manual_seed(0)
    plain = Stack(n, segments=0)
    ck = Stack(n, segments=segments)
    ck.load_state_dict(plain.state_dict())
    return plain, ck


@pytest.mark.parametrize("segments", [1, 2, 3, 8])
def test_gradients_identical(segments):
    plain, ck = _pair(8, segments)
    x = torch.randn(16, 64)
    (gp, gx), (gc, gcx) = grads(plain, x), grads(ck, x)
    assert torch.allclose(gp, gc, atol=1e-6) and torch.allclose(gx, gcx, atol=1e-6)


def test_outputs_identical():
    plain, ck = _pair()
    x = torch.randn(4, 64)
    assert torch.allclose(plain(x), ck(x), atol=1e-6)


def test_fewer_saved_tensors_and_bytes():
    full, *_ = saved_after_forward(16, 0)
    ck, *_ = saved_after_forward(16, 4)
    assert ck["tensors"] < full["tensors"] and ck["bytes"] < full["bytes"] / 2


def test_saved_scales_linearly_without_checkpointing():
    a, *_ = saved_after_forward(4, 0)
    b, *_ = saved_after_forward(8, 0)
    assert b["tensors"] == 2 * a["tensors"] and b["bytes"] == 2 * a["bytes"]


def test_one_extra_forward_pass():
    n = 8
    plain, ck = _pair(n, 4)
    x = torch.randn(4, 64)
    (plain(x) ** 2).sum().backward()
    (ck(x) ** 2).sum().backward()
    assert plain.forward_calls() == n and ck.forward_calls() == 2 * n


def test_count_saved_excludes_parameters():
    lin = torch.nn.Linear(4, 4)
    x = torch.randn(3, 4, requires_grad=True)
    with count_saved(lin) as info:
        lin(x)
    assert info["bytes"] == x.numel() * 4                     # only the input, not the weight


def test_sqrt_rule():
    assert best_segments(16) == 4 and best_segments(100) == 10
    assert stored_units(16, 4) == 8 < stored_units(16, 1) == 17
    for n in (9, 25, 64, 200):
        assert stored_units(n, best_segments(n)) <= 2 * math.sqrt(n) + 1      # the minimum of k + n/k is 2 sqrt(n)


def test_measured_peak_follows_the_model():
    n, b = 32, 32 * 64 * 4
    u = saved_after_forward(1, 0)[0]["bytes"]                 # bytes one block saves
    ks = (1, 2, 4, 8, 16, 32)
    peaks = {k: peak_estimate(n, k) for k in ks}
    for k in ks:
        assert peaks[k] == stored_units(n, k, u, b)
    assert min(peaks, key=peaks.get) == min(ks, key=lambda k: stored_units(n, k, u, b))
    assert peaks[8] < saved_after_forward(n, 0)[0]["bytes"] / 4


def test_general_rule_is_sqrt_of_n_times_ratio():
    for n, ratio in [(64, 10.0), (100, 4.0), (400, 1.0)]:
        assert stored_units(n, best_segments(n, ratio, 1.0), ratio, 1.0) <= 2 * math.sqrt(n * ratio) + ratio + 1
