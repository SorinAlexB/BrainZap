import math

import pytest
import torch

from mixedprec import (DynamicLossScaler, format_facts, has_inf_or_nan, max_relative_error,
                       sequential_sum, smallest_subnormal, stall_point, unit_roundoff)


def test_format_facts_match_known_values():
    assert format_facts("fp16")["max"] == 65504.0
    assert format_facts("fp16")["eps"] == 2 ** -10
    assert format_facts("bf16")["eps"] == 2 ** -7
    assert format_facts("bf16")["max"] > 3e38       # same exponent range as float32
    assert format_facts("fp32")["eps"] == 2 ** -23


def test_smallest_subnormals():
    assert smallest_subnormal("fp16") == 2.0 ** -24
    assert smallest_subnormal("fp32") == 2.0 ** -149
    assert smallest_subnormal("bf16") == 2.0 ** -133
    assert torch.tensor(2.0 ** -24, dtype=torch.float16) > 0
    assert torch.tensor(2.0 ** -25, dtype=torch.float16) == 0   # half of it rounds to even: zero


def test_rounding_error_below_unit_roundoff():
    torch.manual_seed(0)
    x = torch.rand(50_000) + 0.1
    for name in ("fp16", "bf16"):
        assert max_relative_error(x, name) <= unit_roundoff(name)
        assert max_relative_error(x, name) > 0.9 * unit_roundoff(name)   # and it is nearly attained


def test_stall_points():
    assert stall_point("fp16") == 2048
    assert stall_point("bf16") == 256


def test_sequential_sum_accumulator_matters():
    torch.manual_seed(0)
    v = (torch.rand(4096) * torch.rand(4096)).to(torch.float16)
    exact = float(v.double().sum())
    assert abs(sequential_sum(v, "fp32") - exact) / exact < 1e-5
    assert abs(sequential_sum(v, "fp16") - exact) / exact > 1e-2
    assert sequential_sum(torch.ones(1000), "bf16") == 256.0


def test_master_weight_update_lost_in_fp16():
    w16 = torch.tensor(1.0, dtype=torch.float16)
    assert w16 + torch.tensor(1e-4, dtype=torch.float16) == w16
    w32 = torch.tensor(1.0)
    assert w32 + 1e-4 != w32


def test_loss_scaling_rescues_small_gradients():
    g = torch.tensor([2e-8, 1e-7, 3e-5])
    assert g.half()[0] == 0
    scaled = (g * 1024).half().float() / 1024
    assert scaled[0] > 0 and scaled[2] == pytest.approx(3e-5, rel=1e-3)


def test_dynamic_scaler_state_machine():
    s = DynamicLossScaler(init_scale=16.0, growth_interval=3)
    trace = []
    for inf in [False, False, False, True, False, False, False]:
        applied = s.update(inf)
        trace.append((s.scale, applied))
    assert trace == [(16.0, True), (16.0, True), (32.0, True), (16.0, False),
                     (16.0, True), (16.0, True), (32.0, True)]


def test_dynamic_scaler_matches_torch_gradscaler():
    events = [False, False, False, True, False, False, False, False, False, False, True, True]
    p = torch.nn.Parameter(torch.ones(2))
    opt = torch.optim.SGD([p], lr=0.1)
    ref = torch.amp.GradScaler("cpu", init_scale=16.0, growth_interval=3)
    mine = DynamicLossScaler(16.0, growth_interval=3)
    for inf in events:
        opt.zero_grad()
        ref.scale((p * p).sum()).backward()
        if inf:
            p.grad.fill_(float("inf"))
        ref.step(opt)
        ref.update()
        mine.update(inf)
        assert ref.get_scale() == mine.scale


def test_has_inf_or_nan():
    assert has_inf_or_nan([torch.tensor([1.0, float("nan")])])
    assert has_inf_or_nan([torch.ones(2), torch.tensor([float("inf")])])
    assert not has_inf_or_nan([torch.ones(3)])
    assert math.isfinite(1.0)
