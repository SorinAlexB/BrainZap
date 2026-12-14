import warnings

import numpy as np
import pytest

from quantize_scratch import (QParams, choose_qparams, clip_range_percentile, dequantize, error_stats,
                              fake_quant, int8_linear, int_range, max_safe_inner_dim, quantize,
                              quantize_per_channel)


def test_int_ranges():
    assert int_range(8, True) == (-127, 127)
    assert int_range(8, False) == (0, 255)
    assert int_range(4, True) == (-7, 7)


def test_hand_worked_asymmetric_example():
    qp = choose_qparams(-0.5, 1.0, 8, symmetric=False)
    assert qp.scale == pytest.approx(1.5 / 255) and qp.zero_point == 85
    q = quantize(np.array([-0.5, 0.0, 0.3, 1.0]), qp)
    assert q.tolist() == [0, 85, 136, 255]
    assert dequantize(q, qp)[1] == 0.0                      # zero is exact


def test_symmetric_example_and_clamping():
    qp = choose_qparams(-0.4, 1.0, 8, symmetric=True)
    assert qp.zero_point == 0 and qp.scale == pytest.approx(1 / 127)
    assert quantize(np.array([0.3, 5.0, -5.0]), qp).tolist() == [38, 127, -127]


def test_rounding_error_bounded_by_half_step():
    rng = np.random.default_rng(0)
    x = rng.uniform(-3, 5, size=10_000)
    for sym in (True, False):
        qp = choose_qparams(x.min(), x.max(), 8, sym)
        err = np.abs(dequantize(quantize(x, qp), qp) - x)
        assert err.max() <= qp.scale / 2 + 1e-12


def test_mse_matches_step_squared_over_12():
    x = np.random.default_rng(1).uniform(-1, 1, size=200_000)
    qp = choose_qparams(-1, 1, 8)
    mse = error_stats(x, dequantize(quantize(x, qp), qp))["mse"]
    assert mse == pytest.approx(qp.scale ** 2 / 12, rel=0.02)


def test_sqnr_gains_about_6db_per_bit():
    x = np.random.default_rng(2).uniform(-1, 1, size=200_000)
    sq = []
    for b in (4, 5, 6, 7, 8):
        qp = choose_qparams(-1, 1, b)
        sq.append(error_stats(x, dequantize(quantize(x, qp), qp))["sqnr_db"])
    assert all(5.9 < d < 6.7 for d in np.diff(sq))   # 6.02 dB per bit, a little more at low bits


def test_outlier_inflates_bulk_error_and_clipping_trades_it_away():
    rng = np.random.default_rng(3)
    x = rng.normal(size=10_000)
    x[0] = 100.0
    full = choose_qparams(x.min(), x.max(), 8, symmetric=False)
    lo, hi = clip_range_percentile(x, 99.9)
    clipped = choose_qparams(lo, hi, 8, symmetric=False)
    xf, xc = dequantize(quantize(x, full), full), dequantize(quantize(x, clipped), clipped)
    bulk = slice(1, None)
    assert error_stats(x[bulk], xc[bulk])["mse"] < error_stats(x[bulk], xf[bulk])["mse"] / 20
    assert abs(xc[0] - x[0]) > 90 and abs(xf[0] - x[0]) < full.scale     # the outlier itself is lost


def test_per_channel_protects_small_rows():
    rng = np.random.default_rng(4)
    W = rng.normal(size=(8, 64)) * np.array([0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0])[:, None]
    small = slice(0, 1)
    sq_t = error_stats(W[small], fake_quant(W, 8, per_channel=False)[small])["sqnr_db"]
    sq_c = error_stats(W[small], fake_quant(W, 8, per_channel=True)[small])["sqnr_db"]
    assert sq_c > sq_t + 30           # the quietest row is almost erased by a per-tensor scale


def test_int8_linear_equals_dequantized_float_matmul():
    rng = np.random.default_rng(5)
    x, W, b = rng.normal(size=(7, 32)), rng.normal(size=(5, 32)), rng.normal(size=5)
    qx = choose_qparams(x.min(), x.max(), 8, symmetric=False)
    xq = quantize(x, qx)
    Wq, ws = quantize_per_channel(W)
    y_int = int8_linear(xq, qx, Wq, ws, b)
    y_ref = dequantize(xq, qx) @ (Wq * ws[:, None]).T + b
    np.testing.assert_allclose(y_int, y_ref, atol=1e-9)
    assert np.abs(y_int - (x @ W.T + b)).max() < 0.2          # close to the float answer


def test_accumulator_bound():
    assert max_safe_inner_dim() == 65793
    k = max_safe_inner_dim()
    assert k * 255 * 128 <= 2 ** 31 - 1 < (k + 1) * 255 * 128


def test_all_zero_tensor_has_valid_scale():
    qp = choose_qparams(0.0, 0.0, 8, symmetric=True)
    assert qp.scale == 1.0
    assert choose_qparams(0.0, 0.0, 8, symmetric=False).scale == 1.0


def test_matches_torch_if_available():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(6)
    x = rng.normal(size=500).astype(np.float32)
    qp = choose_qparams(float(x.min()), float(x.max()), 8, symmetric=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            tq = torch.quantize_per_tensor(torch.tensor(x), qp.scale, qp.zero_point, torch.quint8)
        except (AttributeError, RuntimeError):
            pytest.skip("torch quantized tensors unavailable")
        assert np.array_equal(tq.int_repr().numpy(), quantize(x, qp))
        W = rng.normal(size=(6, 10)).astype(np.float32)
        q, s = quantize_per_channel(W.astype(np.float64))
        tpc = torch.quantize_per_channel(torch.tensor(W), torch.tensor(s), torch.zeros(6, dtype=torch.int64), 0, torch.qint8)
        assert np.array_equal(tpc.int_repr().numpy(), q)
