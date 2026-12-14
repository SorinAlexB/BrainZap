import numpy as np
import pytest

from edge_model import accuracy, linear_weights, load_data, make_mlp, train
from edge_solutions import (best_clip_percentile, breakeven_calls, fixed_point_requant, layer_sensitivity, max_rounding_error,
                            model_size_bytes, quantize_multiplier)
from quantize_scratch import choose_qparams, dequantize, quantize


def test_max_rounding_error_holds_empirically():
    x = np.random.default_rng(0).uniform(-2, 3, 50_000)
    bound = max_rounding_error(-2, 3, 8, symmetric=False)
    qp = choose_qparams(-2, 3, 8, symmetric=False)
    assert np.abs(dequantize(quantize(x, qp), qp) - x).max() <= bound + 1e-12
    assert bound == pytest.approx(5 / 255 / 2)


def test_best_clip_percentile_depends_on_bit_width():
    x = np.random.default_rng(0).normal(size=100_000)
    assert best_clip_percentile(x, bits=8) == 99.99
    assert best_clip_percentile(x, bits=4) == 99.0
    assert best_clip_percentile(x, candidates=(100.0,), bits=4) == 100.0


def test_model_size_bytes_matches_chapter_model():
    shapes = [(128, 64), (64, 128), (10, 64)]
    assert model_size_bytes(shapes, 8) == 18640            # int8 weights + float32 scales and biases
    assert model_size_bytes(shapes, 32, per_channel=False) == 4 * 17024 + 4 * 3 + 4 * 202
    assert model_size_bytes([(3, 3)], 4) == 5 + 12 + 12     # 9 nibbles = 4.5 -> 5 bytes


@pytest.mark.parametrize("m", [0.0012, 0.0731, 0.4999, 0.5, 0.9999])
def test_fixed_point_requant_within_one_lsb(m):
    m0, shift = quantize_multiplier(m)
    assert 2 ** 30 <= m0 < 2 ** 31
    acc = np.random.default_rng(2).integers(-2 ** 24, 2 ** 24, size=5000)
    approx = fixed_point_requant(acc, m0, shift)
    exact = np.floor(acc * m + 0.5)          # round half up, like the integer version
    assert np.abs(approx - exact).max() <= 1
    assert (approx == exact).mean() > 0.97       # m0 is rounded, so rare near-ties differ


def test_quantize_multiplier_validation():
    with pytest.raises(ValueError):
        quantize_multiplier(1.5)
    with pytest.raises(ValueError):
        quantize_multiplier(0.0)


def test_layer_sensitivity():
    Xtr, Xte, ytr, yte = load_data()
    L = linear_weights(train(make_mlp(), Xtr, ytr, epochs=15))
    base = accuracy(L, Xte, yte)
    s8, s2 = layer_sensitivity(L, Xte, yte, 8), layer_sensitivity(L, Xte, yte, 2)
    assert set(s8) == {0, 1, 2}
    assert all(base - v < 0.01 for v in s8.values())
    assert min(s2.values()) < base - 0.02


def test_breakeven_calls():
    assert breakeven_calls(0.037, 0.056, 2.1) is None
    assert breakeven_calls(12, 8, 40) == 10_000
    assert breakeven_calls(10, 9, 1) == 1_000
