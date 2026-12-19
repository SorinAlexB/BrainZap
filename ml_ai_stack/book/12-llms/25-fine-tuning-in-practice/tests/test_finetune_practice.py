import copy

import pytest
import torch
from torch import nn

from finetune_practice import (IGNORE, add_lora, digits_split, grads_accumulated, grads_full_batch, kv_cache_bytes,
                               lora_params, make_net, mask_prompt, measured_training_bytes, n_trainable,
                               should_finetune, subset, train, accuracy, accuracy_within, training_memory,
                               transformer_activation_bytes, weighted_lm_loss)


def test_sixteen_bytes_per_parameter():
    assert training_memory(1e9, 1e9, "bf16").total == pytest.approx(16e9)
    assert training_memory(1e9, 1e9, "fp32", mixed_precision=False).total == pytest.approx(16e9)
    lora = training_memory(1e9, 1e6, "bf16")
    assert lora.weights == 2e9 and lora.gradients + lora.optimizer + lora.master == pytest.approx(14e6)


def test_calculator_matches_pytorch():
    xtr, _, ytr, _ = digits_split(0)
    net = make_net(0)
    n = sum(p.numel() for p in net.parameters())
    got = measured_training_bytes(net, xtr[:16], ytr[:16])
    pred = training_memory(n, n, "fp32", mixed_precision=False)
    assert got == {"weights": int(pred.weights), "gradients": int(pred.gradients), "optimizer": int(pred.optimizer)}


def test_lora_param_count_and_zero_start():
    assert lora_params(4096, 4096, 16, 1) == 16 * 8192
    net = make_net(0)
    x = torch.randn(5, 64)
    before = net(x)
    add_lora(net, 4)
    assert torch.allclose(net(x), before)
    assert n_trainable(net) == 4 * (64 + 64) + 4 * (64 + 64) + 4 * (64 + 10)


def test_activation_and_kv_formulas():
    # one layer, s=2, b=1, h=4, a=1: 2*1*4*(34 + 5*1*2/4) = 8 * 36.5
    assert transformer_activation_bytes(2, 1, 4, 1, 1) == pytest.approx(8 * 36.5)
    assert kv_cache_bytes(2, 3, 4, 5, 6, "fp32") == 2 * 2 * 3 * 4 * 5 * 6 * 4


def test_gradient_accumulation_exact():
    xtr, _, ytr, _ = digits_split(0)
    net = make_net(1)
    g1 = grads_full_batch(net, xtr[:48], ytr[:48])
    g2 = grads_accumulated(net, xtr[:48], ytr[:48], micro=3)
    assert torch.allclose(g1, g2, atol=1e-6)


def test_prompt_mask_matches_ignore_index():
    torch.manual_seed(1)
    logits = torch.randn(3, 5, 7)
    targets = torch.randint(0, 7, (3, 5))
    targets[2, 4] = IGNORE
    plen = torch.tensor([1, 2, 3])
    w = mask_prompt(targets, plen)
    masked = targets.clone()
    for i, k in enumerate(plen.tolist()):
        masked[i, :k] = IGNORE
    ref = nn.functional.cross_entropy(logits.reshape(-1, 7), masked.reshape(-1), ignore_index=IGNORE)
    assert weighted_lm_loss(logits, targets, w).item() == pytest.approx(ref.item(), rel=1e-6)
    assert w[2, 4] == 0


def test_forgetting_and_replay():
    torch.set_num_threads(1)
    xtr, xte, ytr, yte = digits_split(0)
    xa, ya = subset(xtr, ytr, range(5)); xb, yb = subset(xtr, ytr, range(5, 10))
    xat, yat = subset(xte, yte, range(5))
    base = train(make_net(0), xa, ya, 400, 3e-3)
    plain = train(copy.deepcopy(base), xb, yb, 300, 1e-3, seed=1)
    replay = train(copy.deepcopy(base), xb, yb, 300, 1e-3, seed=1, replay=(xa, ya), replay_frac=0.25)
    assert accuracy(base, xat, yat) > 0.95
    assert accuracy(plain, xat, yat) < 0.1
    assert accuracy(replay, xat, yat) > 0.8
    assert accuracy_within(plain, xat, yat, range(5)) > accuracy(plain, xat, yat)


def test_decision_rule():
    kw = dict(needs_new_knowledge=False, needs_format_or_style=True, prompt_and_rag_tried=True,
              has_examples=1000, latency_or_cost_bound=False)
    assert should_finetune(**kw) == "fine-tune"
    assert should_finetune(**{**kw, "prompt_and_rag_tried": False}) == "prompt first"
    assert should_finetune(**{**kw, "needs_new_knowledge": True, "needs_format_or_style": False}) == "RAG"
    assert should_finetune(**{**kw, "has_examples": 10}) == "collect data"
