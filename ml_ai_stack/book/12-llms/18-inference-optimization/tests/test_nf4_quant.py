import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))

from nf4_quant import (bits_per_weight, double_dequantize, double_quantize, int4_levels, mse, nf4_levels,  # noqa: E402
                       quantize_blockwise, dequantize_blockwise, quantize_dequantize)

# the 16 values published in the QLoRA paper (rounded to 4 places)
QLORA = [-1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0.0, 0.0796, 0.1609, 0.2461, 0.3379,
         0.4407, 0.5626, 0.7230, 1.0]


def test_levels_zero_ends_sorted_and_count():
    lv = nf4_levels()
    assert lv.numel() == 16 and bool((lv[1:] > lv[:-1]).all())
    assert lv.min() == -1.0 and lv.max() == 1.0
    assert (lv == 0).sum() == 1                                          # an exact zero


def test_levels_match_published_values():
    assert torch.allclose(nf4_levels(), torch.tensor(QLORA), atol=2e-4)


def test_levels_are_normal_quantiles_up_to_scale():
    lv = nf4_levels()
    pos = lv[lv > 0]
    # equal-probability design: spacing grows towards the tails like a normal quantile function
    assert (pos[1:] - pos[:-1]).diff().abs().max() < 0.2
    assert (lv[1:] - lv[:-1])[:7].argmin() >= 4                       # negative side: gaps shrink toward 0


def test_nf4_beats_int4_on_gaussian():
    torch.manual_seed(0)
    w = torch.randn(256, 256)
    e_nf4 = mse(quantize_dequantize(w, nf4_levels()), w)
    e_int4 = mse(quantize_dequantize(w, int4_levels()), w)
    assert e_nf4 < e_int4


def test_int4_beats_nf4_on_uniform():
    torch.manual_seed(0)
    w = torch.rand(256, 256) * 2 - 1
    assert mse(quantize_dequantize(w, int4_levels()), w) < mse(quantize_dequantize(w, nf4_levels()), w)


def test_roundtrip_error_bounded_by_half_gap_times_absmax():
    torch.manual_seed(1)
    w = torch.randn(10, 70)                                              # not a multiple of 64: exercises padding
    codes, absmax, pad = quantize_blockwise(w, nf4_levels())
    back = dequantize_blockwise(codes, absmax, nf4_levels(), w.shape, pad)
    assert back.shape == w.shape and codes.max() < 16
    gap = (nf4_levels()[1:] - nf4_levels()[:-1]).max()
    assert (back - w).abs().max() <= gap / 2 * absmax.max() + 1e-6


def test_zero_is_preserved():
    w = torch.zeros(64)
    w[3] = 2.0
    out = quantize_dequantize(w, nf4_levels())
    assert out[0] == 0 and torch.isclose(out[3], torch.tensor(2.0))


def test_double_quantization_small_extra_error_and_fewer_bits():
    torch.manual_seed(0)
    w = torch.randn(512, 512) * torch.rand(512, 1) * 3
    single = quantize_dequantize(w, nf4_levels())
    double = quantize_dequantize(w, nf4_levels(), double=True)
    assert mse(double, w) < 1.01 * mse(single, w)
    assert bits_per_weight(double=True) < bits_per_weight()
    assert abs(bits_per_weight() - 4.5) < 1e-12 and abs(bits_per_weight(double=True) - 4.127) < 1e-3


def test_double_quantize_roundtrip_of_scales():
    s = torch.rand(1000) + 0.5
    back = double_dequantize(*double_quantize(s))
    assert back.shape == s.shape and (back - s).abs().max() < 0.5 / 127 * 1.0 + 1e-6
