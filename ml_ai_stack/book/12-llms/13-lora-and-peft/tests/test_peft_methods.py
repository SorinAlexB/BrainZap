import copy

import pytest
import torch
import torch.nn.functional as F

from lora import count_parameters
from lora_gpt import GPTConfig, TinyGPT
from peft_methods import (SoftPromptGPT, add_ia3, apply_bitfit, apply_matrix_lora, ia3_parameter_count,
                          matrix_lora_parameter_count)

D, L = 16, 2


def make(seed=0):
    torch.manual_seed(seed)
    return TinyGPT(GPTConfig(vocab_size=30, block_size=16, n_layer=L, n_head=2, d_model=D))


def one_step(model, ids):
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.5)
    loss = F.cross_entropy(model(ids[:, :-1]).flatten(0, 1), ids[:, 1:].flatten())
    opt.zero_grad()
    loss.backward()
    opt.step()


def snapshot(model):
    return {n: p.detach().clone() for n, p in model.named_parameters()}


def changed(before, model):
    return {n for n, p in model.named_parameters() if not torch.equal(before[n], p.detach())}


IDS = torch.randint(0, 30, (4, 12), generator=torch.Generator().manual_seed(1))


def test_soft_prompt_shapes_params_and_frozen_base():
    base = make()
    m = SoftPromptGPT(copy.deepcopy(base), k=4)
    assert m.cfg.block_size == 12 and m(IDS).shape == (4, 12, 30)
    assert count_parameters(m, trainable_only=True) == 4 * D
    before = snapshot(m)
    one_step(m, IDS)
    assert changed(before, m) == {"prompt"}


def test_ia3_starts_as_identity_has_formula_count_and_freezes_the_rest():
    base = make()
    m = add_ia3(copy.deepcopy(base))
    assert torch.allclose(m(IDS), base(IDS), atol=1e-6)
    assert count_parameters(m, trainable_only=True) == ia3_parameter_count(D, L) == L * (2 * D + 4 * D)
    before = snapshot(m)
    one_step(m, IDS)
    assert all(n.endswith((".l_k", ".l_v", ".l")) for n in changed(before, m)) and changed(before, m)


def test_bitfit_trains_only_biases():
    m = apply_bitfit(make())
    n_bias = sum(p.numel() for n, p in m.named_parameters() if n.endswith("bias"))
    assert count_parameters(m, trainable_only=True) == n_bias
    before = snapshot(m)
    one_step(m, IDS)
    assert changed(before, m) and all(n.endswith("bias") for n in changed(before, m))


@pytest.mark.parametrize("matrices", ["qv", "attention", "ffn", "all"])
def test_matrix_lora_counts_identity_and_frozen_base(matrices):
    base = make()
    r = 3
    m = apply_matrix_lora(copy.deepcopy(base), r, 2 * r, matrices)
    assert torch.allclose(m(IDS), base(IDS), atol=1e-6)  # B starts at zero
    assert count_parameters(m, trainable_only=True) == matrix_lora_parameter_count(D, L, r, matrices)
    before = snapshot(m)
    one_step(m, IDS)
    assert changed(before, m) and all(n.split(".")[-1] in ("A", "B") or ".A." in n or ".B." in n for n in changed(before, m))


def test_qv_lora_leaves_keys_untouched():
    base = make()
    m = apply_matrix_lora(copy.deepcopy(base), 3, 6, "qv")
    blk = m.blocks[0].attn.qkv
    for B in blk.B:
        B.data.normal_()
    x = torch.randn(2, 5, D)
    out, ref = blk(x), base.blocks[0].attn.qkv(x)
    assert torch.allclose(out[..., D:2 * D], ref[..., D:2 * D]) and not torch.allclose(out[..., :D], ref[..., :D])


def test_bad_matrix_name():
    with pytest.raises(ValueError):
        apply_matrix_lora(make(), 2, 4, "nope")
