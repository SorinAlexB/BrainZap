import math

import pytest
import torch
import torch.nn.functional as F

from gpt_scratch import (GPT, CausalSelfAttention, CharTokenizer, GPTConfig, LayerNorm, count_parameters,
                         estimate_loss, gelu, get_batch, train_gpt)
from gpt_solutions import gpt_param_formula, padded_attention, perplexity_from_loss, sdpa_attention

TEXT = ("First Citizen:\nBefore we proceed any further, hear me speak.\n\nAll:\nSpeak, speak.\n\n"
        "First Citizen:\nYou are all resolved rather to die than to famish?\n\nAll:\nResolved. resolved.\n\n") * 20


def small_cfg(**kw):
    base = dict(vocab_size=30, context_length=16, d_model=32, n_heads=4, n_layers=2)
    base.update(kw)
    return GPTConfig(**base)


def test_tokenizer_round_trip():
    tok = CharTokenizer(TEXT)
    assert tok.decode(tok.encode(TEXT[:200])) == TEXT[:200]


def test_layernorm_matches_torch():
    torch.manual_seed(0)
    x = torch.randn(4, 7, 32) * 3 + 1
    ours, ref = LayerNorm(32), torch.nn.LayerNorm(32)
    with torch.no_grad():
        ours.scale.uniform_(0.5, 1.5); ours.shift.uniform_(-1, 1)
        ref.weight.copy_(ours.scale); ref.bias.copy_(ours.shift)
    assert torch.allclose(ours(x), ref(x), atol=1e-5)


def test_gelu_matches_torch():
    x = torch.linspace(-6, 6, 1001)
    assert torch.allclose(gelu(x), F.gelu(x, approximate="tanh"), atol=1e-6)


def test_attention_is_causal():
    torch.manual_seed(0)
    attn = CausalSelfAttention(small_cfg())
    x = torch.randn(2, 10, 32)
    y = attn(x)
    w = attn.last_weights
    assert torch.allclose(w.sum(-1), torch.ones(2, 4, 10))
    assert torch.all(w.triu(diagonal=1) == 0)
    # changing a future token must not change earlier outputs
    x2 = x.clone(); x2[:, 7:] = torch.randn(2, 3, 32)
    assert torch.allclose(attn(x2)[:, :7], y[:, :7], atol=1e-6)


def test_attention_matches_sdpa():
    torch.manual_seed(1)
    attn = CausalSelfAttention(small_cfg())
    x = torch.randn(3, 12, 32)
    assert torch.allclose(attn(x), sdpa_attention(attn, x), atol=1e-5)


def test_padded_attention_matches_sdpa_and_ignores_padding():
    torch.manual_seed(2)
    attn = CausalSelfAttention(small_cfg())
    x = torch.randn(3, 12, 32)
    pad = torch.zeros(3, 12, dtype=torch.bool)
    pad[0, :4] = True          # left padding of different lengths
    pad[1, :7] = True
    real = ~pad
    mine = padded_attention(attn, x, pad)
    assert torch.allclose(mine[real], sdpa_attention(attn, x, pad)[real], atol=1e-5)
    x2 = x.clone()
    x2[pad] = torch.randn(int(pad.sum()), 32)       # change only the padded inputs
    assert torch.allclose(padded_attention(attn, x2, pad)[real], mine[real], atol=1e-6)
    # without padding it is the ordinary causal layer
    none = torch.zeros(3, 12, dtype=torch.bool)
    assert torch.allclose(padded_attention(attn, x, none), attn(x), atol=1e-5)


def test_forward_shapes_and_initial_loss():
    torch.manual_seed(0)
    model = GPT(small_cfg())
    idx = torch.randint(0, 30, (5, 16))
    targets = torch.randint(0, 30, (5, 16))
    logits, loss = model(idx, targets)
    assert logits.shape == (5, 16, 30)
    assert abs(loss.item() - math.log(30)) < 0.2
    with pytest.raises(ValueError):
        model(torch.zeros(1, 17, dtype=torch.long))


def test_weight_tying_and_param_formula():
    for tie in (True, False):
        for cfg in (small_cfg(tie_weights=tie), small_cfg(d_model=48, n_heads=6, n_layers=3, tie_weights=tie)):
            assert count_parameters(GPT(cfg)) == gpt_param_formula(cfg)
    m = GPT(small_cfg())
    assert m.head.weight is m.tok_emb.weight


def test_gpt2_small_count():
    cfg = GPTConfig(vocab_size=50257, context_length=1024, d_model=768, n_heads=12, n_layers=12)
    assert gpt_param_formula(cfg) == 124_412_160


def test_get_batch_targets_are_shifted():
    data = torch.arange(100)
    x, y = get_batch(data, 8, 4, torch.Generator().manual_seed(0))
    assert torch.equal(y, x + 1)


def test_training_reduces_loss():
    torch.manual_seed(0)
    tok = CharTokenizer(TEXT)
    data = torch.tensor(tok.encode(TEXT))
    model = GPT(small_cfg(vocab_size=tok.vocab_size))
    before = estimate_loss(model, data, batches=5, batch_size=16)
    losses = train_gpt(model, data, steps=150, batch_size=16, lr=3e-3, warmup=10)
    after = estimate_loss(model, data, batches=5, batch_size=16)
    assert after < before - 1.0
    assert sum(losses[-20:]) / 20 < sum(losses[:20]) / 20


def test_generate_is_deterministic_and_respects_context():
    torch.manual_seed(0)
    model = GPT(small_cfg())
    start = torch.zeros(1, 1, dtype=torch.long)
    a = model.generate(start, 40, generator=torch.Generator().manual_seed(5))
    b = model.generate(start, 40, generator=torch.Generator().manual_seed(5))
    assert a.shape == (1, 41) and torch.equal(a, b)
    greedy = model.generate(start, 5, temperature=0)
    assert torch.equal(greedy, model.generate(start, 5, temperature=0))
    topk1 = model.generate(start, 5, top_k=1, generator=torch.Generator().manual_seed(9))
    assert torch.equal(topk1, greedy)


def test_perplexity_from_loss():
    assert perplexity_from_loss(math.log(5.22)) == pytest.approx(5.22)


def test_no_positions_one_layer_is_order_blind_two_layers_are_not():
    from gpt_solutions import last_position_changes_when_prefix_shuffled, zero_positions
    torch.manual_seed(0)
    idx = torch.randint(0, 30, (2, 12))
    one, two = GPT(small_cfg(n_layers=1)), GPT(small_cfg(n_layers=2))
    for m in (one, two):  # large random weights make every effect clearly visible
        for p in m.parameters():
            torch.nn.init.normal_(p, std=0.5)
        zero_positions(m)
    assert last_position_changes_when_prefix_shuffled(one, idx) < 1e-4
    assert last_position_changes_when_prefix_shuffled(two, idx) > 1e-3
    with_pos = GPT(small_cfg(n_layers=1))
    for p in with_pos.parameters():
        torch.nn.init.normal_(p, std=0.5)
    assert last_position_changes_when_prefix_shuffled(with_pos, idx) > 1e-3


def test_gpt2_medium_count():
    cfg = GPTConfig(vocab_size=50257, context_length=1024, d_model=1024, n_heads=16, n_layers=24)
    assert gpt_param_formula(cfg) == 354_749_440
