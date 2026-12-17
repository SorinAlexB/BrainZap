import copy

import pytest
import torch

from infer_opt import CachedGPT, GPTConfig, quantize_model
from infer_opt_solutions import exercise4b
from serving_choices import (GGUF_FORMATS, GIB, GPU_FORMATS, acceptance_profile, memory_plan, pick_format,
                             quant_drift)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    m = CachedGPT(GPTConfig(vocab_size=13, context_length=16, d_model=32, n_heads=4, n_layers=1))
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() == 2:
                p.mul_(20)
    return m.eval()


@pytest.fixture(scope="module")
def data():
    return torch.randint(0, 13, (400,), generator=torch.Generator().manual_seed(1))


def test_identical_models_have_zero_drift(model, data):
    d = quant_drift(model, copy.deepcopy(model), data, n_windows=8)
    assert d.kl == pytest.approx(0.0, abs=1e-6)
    assert d.top1_agree == 1.0
    assert d.loss_q == pytest.approx(d.loss_ref)


def test_drift_grows_as_bits_shrink(model, data):
    kl = [quant_drift(model, quantize_model(model, bits=b)[0], data, n_windows=8).kl for b in (8, 4, 2)]
    assert kl[0] < kl[1] < kl[2]
    assert quant_drift(model, quantize_model(model, bits=2)[0], data, n_windows=8).top1_agree < 1.0


def test_self_draft_is_always_accepted(model, data):
    for t in (0, 0.7, 1.0):
        alpha = acceptance_profile(model, copy.deepcopy(model), data, temperature=t, n_windows=4)
        assert torch.allclose(alpha, torch.ones_like(alpha), atol=1e-5)


def test_bigram_table_acceptance_is_a_probability(model, data):
    table = torch.full((13, 13), 1 / 13)
    alpha = acceptance_profile(model, table, data, temperature=1.0, n_windows=4)
    assert alpha.shape == (4 * 16,)
    assert ((alpha > 0) & (alpha <= 1 + 1e-6)).all()
    with pytest.raises(ValueError):
        acceptance_profile(model, table, data, temperature=-1)


def test_memory_plan_matches_hand_count():
    p = memory_plan(8.0, "bf16", n_layers=32, n_kv_heads=8, d_head=128, context=1024, batch=2,
                    memory_gib=100, overhead_gib=0.5)
    assert p.weights_gib == pytest.approx(16e9 / GIB)
    assert p.kv_gib == pytest.approx(2 * 32 * 8 * 128 * 1024 * 2 * 2 / GIB)
    assert p.total_gib == pytest.approx(p.weights_gib + p.kv_gib + 0.5)
    assert p.fits


def test_pick_format_prefers_precision_and_reports_impossible():
    arch = dict(n_layers=32, n_kv_heads=8, d_head=128, context=4096, batch=1)
    assert pick_format(8.0, 1000, GPU_FORMATS, **arch).fmt == "bf16"
    small = pick_format(8.0, 8, GGUF_FORMATS, **arch)
    assert small is not None and GGUF_FORMATS[small.fmt] < 8
    assert pick_format(8.0, 2, GGUF_FORMATS, **arch) is None


def test_exercise4b():
    res = exercise4b()
    assert res["1-layer GPT"][0] == 3
    assert res["bigram table"][1] == pytest.approx(1 / (1 - 0.54), rel=0.01)
