import copy

import pytest
import torch

from bottleneck_adapter import (Adapter, AdaptedBlock, adapter_parameter_count, adapter_state, add_adapters,
                                extra_multiply_adds_per_token, set_adapter)
from lora import count_parameters
from lora_gpt import GPTConfig, TinyGPT, eval_loss


def make_model(seed=0):
    torch.manual_seed(seed)
    return TinyGPT(GPTConfig(vocab_size=30, block_size=16, n_layer=2, n_head=2, d_model=16))


def test_fresh_adapter_is_the_identity():
    h = torch.randn(3, 5, 16)
    assert torch.equal(Adapter(16, 4)(h), h)
    base = make_model()
    ids = torch.randint(0, 30, (2, 10))
    out_before = base(ids)
    model = add_adapters(copy.deepcopy(base), "a", r=4)
    assert torch.allclose(model(ids), out_before, atol=1e-6)


def test_parameter_count_formula():
    assert adapter_parameter_count(64, 15) == 2 * 64 * 15 + 64 + 15
    assert sum(p.numel() for p in Adapter(16, 4).parameters()) == adapter_parameter_count(16, 4)
    model = add_adapters(make_model(), "a", r=4)
    assert count_parameters(model, trainable_only=True) == 2 * 2 * adapter_parameter_count(16, 4)


def test_only_the_active_adapter_trains_and_base_stays_frozen():
    model = add_adapters(make_model(), "a", r=4)
    add_adapters(model, "b", r=4)
    ids = torch.randint(0, 30, (4, 12))
    base_before = {n: p.clone() for n, p in model.named_parameters() if "adapters" not in n}
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
    a_before = adapter_state(model, "a")
    for _ in range(3):
        loss = torch.nn.functional.cross_entropy(model(ids).flatten(0, 1), ids.flatten())
        opt.zero_grad(); loss.backward(); opt.step()
    assert all(torch.equal(p, base_before[n]) for n, p in model.named_parameters() if n in base_before)
    assert all(torch.equal(v, a_before[k]) for k, v in adapter_state(model, "a").items())   # "a" was inactive
    assert any(not torch.equal(v, torch.zeros_like(v)) for k, v in adapter_state(model, "b").items() if "up.weight" in k)


def test_swapping_changes_the_output_and_none_restores_the_base():
    base = make_model()
    model = add_adapters(copy.deepcopy(base), "a", r=4)
    for blk in model.blocks:                                     # make adapter a non-trivial
        torch.nn.init.normal_(blk.adapters["a"]["attn"].up.weight, std=0.5)
    ids = torch.randint(0, 30, (2, 10))
    with_a = model(ids)
    set_adapter(model, None)
    assert torch.allclose(model(ids), base(ids), atol=1e-6) and not torch.allclose(with_a, base(ids), atol=1e-3)
    set_adapter(model, "a")
    assert torch.equal(model(ids), with_a)


def test_adapter_blocks_wrap_once_and_extra_flops_formula():
    model = add_adapters(make_model(), "a", r=4)
    add_adapters(model, "b", r=2)
    assert all(isinstance(b, AdaptedBlock) and not isinstance(b.block, AdaptedBlock) for b in model.blocks)
    assert extra_multiply_adds_per_token(64, 15, 2) == 2 * 2 * 2 * 64 * 15
