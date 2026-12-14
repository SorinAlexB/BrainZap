"""Tests for the sliding-window dataset, dropout behaviour and the GPT-2 weight mapping (12.7)."""
import pytest
import torch

from gpt2_weights import (GPT2_SIZES, assign, export_gpt2_state_dict, gpt2_config, gpt2_param_count,
                          load_gpt2_state_dict, split_fused_qkv)
from gpt_scratch import GPT, GPTConfig, TokenWindowDataset, count_parameters


def test_window_count_and_shift():
    ids = torch.arange(50)
    for L, stride in [(8, 1), (8, 8), (8, 3), (10, 7)]:
        ds = TokenWindowDataset(ids, L, stride)
        assert len(ds) == (50 - L - 1) // stride + 1
        for i in (0, len(ds) - 1):
            x, y = ds[i]
            assert len(x) == len(y) == L and torch.equal(y[:-1], x[1:]) and y[-1] == x[-1] + 1
        with pytest.raises(IndexError):
            ds[len(ds)]


def test_stride_equal_to_length_gives_disjoint_inputs():
    ds = TokenWindowDataset(torch.arange(100), 10, 10)
    seen = torch.cat([ds[i][0] for i in range(len(ds))])
    assert len(seen) == len(set(seen.tolist()))


def _cfg(**kw):
    base = dict(vocab_size=40, context_length=16, d_model=32, n_heads=4, n_layers=2)
    base.update(kw)
    return GPTConfig(**base)


def test_dropout_eval_deterministic_and_rows_sum_to_one():
    torch.manual_seed(0)
    m = GPT(_cfg(dropout=0.2)).eval()
    x = torch.randint(0, 40, (2, 12))
    assert torch.equal(m(x)[0], m(x)[0])
    assert torch.allclose(m.blocks[0].attn.last_dropped.sum(-1), torch.ones(2, 4, 12), atol=1e-5)


def test_dropout_train_zeroes_about_p_of_weights():
    torch.manual_seed(0)
    p = 0.2
    m = GPT(_cfg(dropout=p)).train()
    x = torch.randint(0, 40, (8, 16))
    m(x)
    attn = m.blocks[0].attn
    allowed = (~attn.mask[:16, :16]).expand(8, 4, 16, 16)
    frac = ((attn.last_dropped == 0) & allowed).sum().item() / allowed.sum().item()
    assert abs(frac - p) < 0.03
    assert not torch.equal(m(x)[0], m(x)[0])


def test_mask_is_a_nonpersistent_buffer_and_not_counted():
    m = GPT(_cfg())
    attn = m.blocks[0].attn
    assert "mask" in dict(attn.named_buffers()) and "mask" not in attn.state_dict()
    assert all(not n.endswith("mask") for n, _ in m.named_parameters())


def test_param_count_with_qkv_bias_matches_model_and_gpt2_sizes():
    cfg = _cfg(qkv_bias=True)
    assert count_parameters(GPT(cfg)) == gpt2_param_count(cfg)
    assert gpt2_param_count(gpt2_config("small")) == 124_439_808
    assert gpt2_param_count(gpt2_config("xl")) == 1_557_611_200
    assert set(GPT2_SIZES) == {"small", "medium", "large", "xl"}


def _random_gpt(seed):
    torch.manual_seed(seed)
    m = GPT(_cfg(qkv_bias=True))
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, 0.3)
    return m.eval()


def test_round_trip_gives_identical_logits():
    a, b = _random_gpt(0), _random_gpt(1)
    x = torch.randint(0, 40, (3, 12))
    assert not torch.allclose(a(x)[0], b(x)[0])
    load_gpt2_state_dict(b, export_gpt2_state_dict(a))
    assert torch.equal(a(x)[0], b(x)[0])


def test_exported_names_and_layouts():
    sd = export_gpt2_state_dict(_random_gpt(0))
    assert sd["transformer.h.1.attn.c_attn.weight"].shape == (32, 96)
    assert sd["transformer.h.1.attn.c_attn.bias"].shape == (96,)
    assert sd["transformer.h.0.mlp.c_fc.weight"].shape == (32, 128)
    assert sd["lm_head.weight"].data_ptr() == sd["transformer.wte.weight"].data_ptr()


def test_assign_raises_on_wrong_shape():
    p = torch.nn.Parameter(torch.zeros(3, 4))
    with pytest.raises(ValueError):
        assign(p, torch.zeros(4, 3), "w")
    assign(p, torch.ones(3, 4))
    assert p.sum().item() == 12


def test_split_fused_qkv_order():
    d = 4
    w = torch.cat([torch.full((d, d), 1.0), torch.full((d, d), 2.0), torch.full((d, d), 3.0)], dim=1)
    b = torch.cat([torch.full((d,), 1.0), torch.full((d,), 2.0), torch.full((d,), 3.0)])
    parts = split_fused_qkv(w, b)
    assert [float(pw[0, 0]) for pw, _ in parts] == [1.0, 2.0, 3.0]
    assert [float(pb[0]) for _, pb in parts] == [1.0, 2.0, 3.0]
    with pytest.raises(ValueError):
        split_fused_qkv(torch.zeros(4, 5))


def test_skipped_transpose_changes_logits_without_error():
    a, b = _random_gpt(0), _random_gpt(1)
    sd = export_gpt2_state_dict(a)
    sd["transformer.h.0.attn.c_proj.weight"] = sd["transformer.h.0.attn.c_proj.weight"].T.contiguous()
    load_gpt2_state_dict(b, sd)          # square matrix: no shape error
    x = torch.randint(0, 40, (2, 10))
    assert not torch.allclose(a(x)[0], b(x)[0], atol=1e-3)
    sd["transformer.h.0.mlp.c_fc.weight"] = sd["transformer.h.0.mlp.c_fc.weight"].T.contiguous()
    with pytest.raises(ValueError):
        load_gpt2_state_dict(b, sd)      # non-square: caught
