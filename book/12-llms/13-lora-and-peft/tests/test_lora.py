import copy

import pytest
import torch

from lora import LoRALinear, apply_lora, count_parameters, make_fable_corpus, merge_lora
from lora_gpt import CharTokenizer, GPTConfig, TinyGPT, eval_loss, train_lm
from lora_solutions import energy_captured, finetune_memory_gb, lora_param_count, svd_to_lora

torch.set_num_threads(1)


@pytest.mark.parametrize("d_in,d_out,r", [(16, 16, 1), (32, 8, 4), (8, 40, 3)])
def test_starts_as_identity_change_and_counts(d_in, d_out, r):
    torch.manual_seed(0)
    base = torch.nn.Linear(d_in, d_out)
    layer = LoRALinear(copy.deepcopy(base), r=r, alpha=2 * r)
    x = torch.randn(5, d_in)
    assert torch.equal(layer(x), base(x))
    assert torch.count_nonzero(layer.delta_weight()) == 0
    assert count_parameters(layer, trainable_only=True) == r * (d_in + d_out) == lora_param_count(d_in, d_out, r)
    assert count_parameters(layer) == d_in * d_out + d_out + r * (d_in + d_out)


def test_merged_weight_formula_and_outputs():
    torch.manual_seed(1)
    layer = LoRALinear(torch.nn.Linear(12, 7), r=3, alpha=5)
    with torch.no_grad():
        layer.B.normal_()
        layer.A.normal_()
    merged = layer.merged()
    torch.testing.assert_close(merged.weight, layer.base.weight + (5 / 3) * layer.B @ layer.A)
    torch.testing.assert_close(merged.bias, layer.base.bias)
    x = torch.randn(4, 12)
    torch.testing.assert_close(merged(x), layer(x), atol=1e-5, rtol=1e-5)
    assert torch.linalg.matrix_rank(layer.delta_weight()) == 3


def test_gradients_match_closed_form_at_init():
    torch.manual_seed(2)
    layer = LoRALinear(torch.nn.Linear(6, 5), r=2, alpha=4)
    x = torch.randn(3, 6)
    g = torch.randn(3, 5)                          # upstream gradient dL/dh
    (layer(x) * g).sum().backward()
    assert torch.count_nonzero(layer.A.grad) == 0  # contains B^T = 0
    expected_B = layer.scaling * g.T @ (x @ layer.A.T.detach())
    torch.testing.assert_close(layer.B.grad, expected_B)
    assert layer.base.weight.grad is None


def test_apply_lora_freezes_everything_else_and_merge_restores_size():
    torch.manual_seed(0)
    m = TinyGPT(GPTConfig(vocab_size=20, block_size=16, n_layer=2, n_head=2, d_model=16))
    n = count_parameters(m)
    x = torch.randint(0, 20, (2, 10))
    y0 = m(x)
    apply_lora(m, r=2, alpha=4, targets=("qkv", "proj", "fc1", "fc2"))
    expected = 2 * (2 * (16 + 48) + 2 * (16 + 16) + 2 * (16 + 64) + 2 * (64 + 16))
    assert count_parameters(m, trainable_only=True) == expected
    assert all("A" == n_.split(".")[-1] or "B" == n_.split(".")[-1]
               for n_, p in m.named_parameters() if p.requires_grad)
    torch.testing.assert_close(m(x), y0)
    for layer in [mod for mod in m.modules() if isinstance(mod, LoRALinear)]:
        with torch.no_grad():
            layer.B.normal_(std=0.1)
    y1 = m(x)
    merge_lora(m)
    assert count_parameters(m) == n
    assert not any(isinstance(mod, LoRALinear) for mod in m.modules())
    torch.testing.assert_close(m(x), y1, atol=1e-5, rtol=1e-4)


def test_lora_training_changes_only_adapters_and_lowers_loss():
    text = make_fable_corpus(400, seed=0)
    tok = CharTokenizer(text)
    data = torch.tensor(tok.encode(text))
    torch.manual_seed(0)
    m = TinyGPT(GPTConfig(tok.vocab_size, block_size=32, n_layer=1, n_head=2, d_model=32))
    frozen = {k: v.clone() for k, v in m.state_dict().items()}
    before = eval_loss(m, data, n_batches=5)
    apply_lora(m, r=4, alpha=8, targets=("qkv", "proj", "fc1", "fc2"))
    train_lm(m, data, steps=60, lr=1e-2)
    assert eval_loss(m, data, n_batches=5) < before - 0.5
    sd = m.state_dict()
    for k, v in frozen.items():
        k2 = k
        if k2 not in sd:  # wrapped layers live under .base
            parts = k.split(".")
            k2 = ".".join(parts[:-1] + ["base", parts[-1]])
        torch.testing.assert_close(sd[k2], v, rtol=0, atol=0)


def test_fable_corpus_is_deterministic():
    assert make_fable_corpus(5, 3) == make_fable_corpus(5, 3)
    assert make_fable_corpus(5, 3) != make_fable_corpus(5, 4)
    assert make_fable_corpus(5, 3).count("\n") == 5


def test_memory_estimates():
    assert finetune_memory_gb(7e9, 7e9) == pytest.approx(112.0)
    assert finetune_memory_gb(7e9, 2e7) == pytest.approx((7e9 - 2e7) * 2 / 1e9 + 0.32)
    assert finetune_memory_gb(7e9, 2e7, weight_bytes=0.5) < 4.0


def test_svd_to_lora_eckart_young():
    torch.manual_seed(3)
    delta = torch.randn(20, 12, dtype=torch.float64)
    S = torch.linalg.svdvals(delta)
    for r in (1, 3, 12):
        B, A = svd_to_lora(delta, r)
        assert B.shape == (20, r) and A.shape == (r, 12)
        err = torch.linalg.matrix_norm(delta - B @ A) ** 2
        assert err.item() == pytest.approx((S[r:] ** 2).sum().item(), abs=1e-9)


def test_energy_captured_low_rank_vs_random():
    torch.manual_seed(4)
    low = torch.randn(30, 2) @ torch.randn(2, 30) + 0.01 * torch.randn(30, 30)
    rand = torch.randn(30, 30)
    e_low, e_rand = energy_captured(low, [2])[0], energy_captured(rand, [2])[0]
    assert e_low > 0.99 and e_rand < 0.3
    assert energy_captured(rand, [30])[0] == pytest.approx(1.0)
