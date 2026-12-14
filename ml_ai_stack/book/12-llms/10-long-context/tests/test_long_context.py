import math
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE / "solutions"))

from long_context import (RopeConfig, RopeGPT, alibi_bias, alibi_slopes, apply_rope, attention_flops, causal_mask,  # noqa: E402
                          crossover_length, dense_layer_flops, influence_by_distance, kv_cache_bytes, margin_for_weight,
                          receptive_field, rope_frequencies, rope_wavelengths, sinusoidal_encoding,
                          softmax_weight_on_match, score_matrix_bytes)
import long_context_solutions as sol  # noqa: E402


def test_rope_score_depends_only_on_distance():
    torch.manual_seed(0)
    q, k = torch.randn(16), torch.randn(16)
    def score(m, n):
        return (apply_rope(q[None], torch.tensor([float(m)]))[0] @ apply_rope(k[None], torch.tensor([float(n)]))[0]).item()
    ref = score(5, 2)
    for shift in [0, 7, 100, 4000]:
        assert score(5 + shift, 2 + shift) == pytest.approx(ref, abs=1e-3)
    assert abs(score(2, 5) - ref) > 1e-3          # direction matters


def test_rope_matches_complex_rotation_and_keeps_norm():
    torch.manual_seed(1)
    x = torch.randn(6, 8, dtype=torch.float64)
    pos = torch.arange(6.0, dtype=torch.float64)
    out = apply_rope(x, pos)
    theta = rope_frequencies(8)
    z = torch.complex(x[:, 0::2], x[:, 1::2]) * torch.exp(1j * pos[:, None] * theta[None, :])
    assert torch.allclose(out[:, 0::2], z.real) and torch.allclose(out[:, 1::2], z.imag)
    assert torch.allclose(out.norm(dim=-1), x.norm(dim=-1))
    assert torch.allclose(apply_rope(x, torch.zeros(6, dtype=torch.float64)), x)


def test_rope_frequencies_and_wavelengths():
    th = rope_frequencies(8)
    assert th.tolist() == pytest.approx([1.0, 0.1, 0.01, 0.001])
    assert rope_wavelengths(8)[0].item() == pytest.approx(2 * math.pi)
    with pytest.raises(ValueError):
        rope_frequencies(7)


def test_position_interpolation_scale():
    x = torch.randn(4, 8)
    a = apply_rope(x, torch.tensor([0.0, 4.0, 8.0, 12.0]), scale=0.25)
    b = apply_rope(x, torch.tensor([0.0, 1.0, 2.0, 3.0]))
    assert torch.allclose(a, b, atol=1e-6)


def test_sinusoidal_dot_product_depends_on_offset_only():
    pe = sinusoidal_encoding(100, 16)
    vals = [float(pe[p] @ pe[p + 7]) for p in (0, 13, 60)]
    assert vals == pytest.approx([vals[0]] * 3, abs=1e-4)
    assert pe.shape == (100, 16) and pe[0, 0] == 0 and pe[0, 1] == 1


def test_alibi():
    s = alibi_slopes(8)
    assert s.tolist() == pytest.approx([2.0 ** (-i) for i in range(1, 9)])
    b = alibi_bias(4, 8)
    assert b[0, 3, 0].item() == pytest.approx(-1.5) and b[0, 3, 3].item() == 0
    with pytest.raises(ValueError):
        alibi_slopes(6)


def test_causal_and_window_masks():
    m = causal_mask(5)
    assert m.sum().item() == 15 and not m[0, 1]
    w = causal_mask(6, window=3)
    assert w[5].tolist() == [False, False, False, True, True, True]
    assert w.sum().item() == 1 + 2 + 3 * 4


def test_cost_formulas():
    d = 64
    assert crossover_length(d) == 6 * d
    n = 6 * d
    assert attention_flops(n, d) == pytest.approx(dense_layer_flops(n, d))
    assert attention_flops(100, d, window=10) == 4 * 100 * 10 * d
    assert attention_flops(5, d, window=10) == attention_flops(5, d)        # window larger than n
    assert score_matrix_bytes(1024, 8, 2) == 8 * 1024 * 1024 * 2


def test_kv_cache_llama_shapes():
    assert kv_cache_bytes(32, 32, 128, 1) == 512 * 1024
    assert kv_cache_bytes(80, 8, 128, 1) == 320 * 1024
    assert kv_cache_bytes(32, 8, 128, 4096) == 2 ** 29
    assert kv_cache_bytes(2, 3, 4, 5, batch=6, bytes_per_value=7) == 2 * 2 * 3 * 4 * 5 * 6 * 7


def test_softmax_dilution():
    n, margin = 50, 3.0
    scores = torch.zeros(n)
    scores[0] = margin
    assert softmax_weight_on_match(margin, n) == pytest.approx(torch.softmax(scores, 0)[0].item())
    assert softmax_weight_on_match(margin_for_weight(0.5, n), n) == pytest.approx(0.5)


def test_receptive_field_matches_gradient_reach():
    torch.manual_seed(0)
    for window, layers in [(3, 1), (4, 2), (3, 3)]:
        model = RopeGPT(RopeConfig(vocab_size=10, d_model=16, n_heads=2, n_layers=layers, window=window))
        infl = influence_by_distance(model, seq_len=20)
        nonzero = [j for j, v in enumerate(infl.tolist()) if v > 0]
        assert max(nonzero) == receptive_field(window, layers)
        assert nonzero == list(range(max(nonzero) + 1))


def test_rope_gpt_runs_at_any_length_and_is_causal():
    torch.manual_seed(0)
    model = RopeGPT(RopeConfig(vocab_size=11, d_model=16, n_heads=2, n_layers=2))
    idx = torch.randint(0, 11, (2, 40))
    logits, _ = model(idx)
    assert logits.shape == (2, 40, 11)
    idx2 = idx.clone()
    idx2[:, 30:] = (idx2[:, 30:] + 1) % 11
    logits2, _ = model(idx2)
    assert torch.allclose(logits[:, :30], logits2[:, :30], atol=1e-5)       # the future cannot change the past


# ---- solutions ----

def test_solution_cache_and_window():
    assert sol.cache_gib(24, 4, 64, 100_000, 4, 1) == pytest.approx(4.5776, abs=1e-3)
    assert sol.cache_gib(24, 16, 64, 100_000, 4, 1) == pytest.approx(4 * sol.cache_gib(24, 4, 64, 100_000, 4, 1))
    assert sol.max_window(4096, 0.25) == 6144
    n, d, w = 10_000, 4096, sol.max_window(4096, 0.25)
    assert attention_flops(n, d, int(w)) / dense_layer_flops(n, d) == pytest.approx(0.25)


def test_solution_incomplete_pairs():
    assert sol.incomplete_pairs(64, 2048) == 11
    assert sol.incomplete_pairs(64, 4096) == 9


def test_solution_alibi_weights():
    w = sol.alibi_weights(64, 0.5)
    assert w.sum().item() == pytest.approx(1.0)
    assert (w[1:] / w[:-1]).tolist() == pytest.approx([math.exp(0.5)] * 63)
    assert sol.alibi_weights(64, 1 / 256).max().item() < 0.03
    assert w.max().item() > 0.35


def test_solution_rolling_cache_equals_windowed_attention():
    torch.manual_seed(3)
    T, d = 25, 8
    q, k, v = torch.randn(T, d), torch.randn(T, d), torch.randn(T, d)
    for window in [1, 4, 7, 25]:
        a = sol.decode_with_cache(q, k, v, window)
        b = sol.full_window_attention(q, k, v, window)
        assert torch.allclose(a, b, atol=1e-5), window


def test_rolling_cache_order_and_size():
    c = sol.RollingCache(3, 2)
    for t in range(5):
        c.append(torch.full((2,), float(t)), torch.full((2,), float(10 + t)))
    k, v = c.get()
    assert k[:, 0].tolist() == [2.0, 3.0, 4.0] and v[:, 0].tolist() == [12.0, 13.0, 14.0]
    assert c.k.shape == (3, 2)
