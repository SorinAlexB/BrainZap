"""Affine integer quantization from scratch (chapter 14.7).

The map is  x_hat = scale * (q - zero_point)  with q an integer in [qmin, qmax].
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class QParams:
    scale: float
    zero_point: int
    qmin: int
    qmax: int


def int_range(bits: int, signed: bool) -> tuple[int, int]:
    """Integer range of a `bits`-bit code. Signed ranges are restricted to be symmetric
    ([-127, 127] for 8 bits), which keeps the zero point at exactly 0."""
    if signed:
        hi = 2 ** (bits - 1) - 1
        return -hi, hi
    return 0, 2 ** bits - 1


def choose_qparams(xmin: float, xmax: float, bits: int = 8, symmetric: bool = True) -> QParams:
    """Scale and zero point covering [xmin, xmax].

    Symmetric: signed codes, zero point 0, scale = max(|xmin|, |xmax|) / qmax.
    Asymmetric: unsigned codes, scale = (xmax - xmin) / (qmax - qmin), with the range
    widened to include 0 so that 0.0 is represented exactly (needed for padding and ReLU).
    """
    if symmetric:
        qmin, qmax = int_range(bits, signed=True)
        m = max(abs(xmin), abs(xmax))
        return QParams(m / qmax if m > 0 else 1.0, 0, qmin, qmax)
    qmin, qmax = int_range(bits, signed=False)
    xmin, xmax = min(xmin, 0.0), max(xmax, 0.0)
    scale = (xmax - xmin) / (qmax - qmin) if xmax > xmin else 1.0
    zp = int(np.clip(round(qmin - xmin / scale), qmin, qmax))
    return QParams(scale, zp, qmin, qmax)


def quantize(x: np.ndarray, qp: QParams) -> np.ndarray:
    """q = clamp(round(x / scale) + zero_point, qmin, qmax); ties round to even."""
    q = np.clip(np.round(x / qp.scale) + qp.zero_point, qp.qmin, qp.qmax)
    return q.astype(np.int32)


def dequantize(q: np.ndarray, qp: QParams) -> np.ndarray:
    return (qp.scale * (q.astype(np.float64) - qp.zero_point))


def per_channel_scales(W: np.ndarray, bits: int = 8) -> np.ndarray:
    """One symmetric scale per output row of W (shape out x in)."""
    qmax = int_range(bits, signed=True)[1]
    m = np.abs(W).max(axis=1)
    return np.where(m > 0, m / qmax, 1.0)


def quantize_per_channel(W: np.ndarray, bits: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row quantization. Returns (int codes, scales)."""
    qmin, qmax = int_range(bits, signed=True)
    s = per_channel_scales(W, bits)
    q = np.clip(np.round(W / s[:, None]), qmin, qmax).astype(np.int32)
    return q, s


def error_stats(x: np.ndarray, xhat: np.ndarray) -> dict[str, float]:
    err = xhat - x
    mse = float((err ** 2).mean())
    power = float((x ** 2).mean())
    return {"max_abs": float(np.abs(err).max()), "mse": mse,
            "sqnr_db": float(10 * np.log10(power / mse)) if mse > 0 else float("inf")}


def clip_range_percentile(x: np.ndarray, pct: float) -> tuple[float, float]:
    """Range covering the central pct percent of values (pct=100 is min/max)."""
    lo = (100 - pct) / 2
    return float(np.percentile(x, lo)), float(np.percentile(x, 100 - lo))


def fake_quant(x: np.ndarray, bits: int, per_channel: bool = False) -> np.ndarray:
    """Quantize then dequantize: the float tensor you would get back on the device."""
    if per_channel and x.ndim == 2:
        q, s = quantize_per_channel(x, bits)
        return q * s[:, None]
    qp = choose_qparams(float(x.min()), float(x.max()), bits, symmetric=True)
    return dequantize(quantize(x, qp), qp)


def int8_linear(xq: np.ndarray, qx: QParams, Wq: np.ndarray, w_scales: np.ndarray,
                bias: np.ndarray | None = None) -> np.ndarray:
    """y = x @ W.T + b computed with integer arithmetic.

    xq: (n, k) activation codes (zero point qx.zero_point), Wq: (m, k) symmetric weight
    codes, w_scales: (m,) per-row scales. The inner sum uses int32 accumulation:

        sum_k (xq - zx) * Wq = sum_k xq * Wq  -  zx * sum_k Wq

    and the float scale sx * sw_j is applied once per output element at the end.
    """
    acc = xq.astype(np.int32) @ Wq.astype(np.int32).T            # (n, m) int32
    acc = acc - qx.zero_point * Wq.astype(np.int32).sum(axis=1)[None, :]
    y = acc.astype(np.float64) * (qx.scale * w_scales)[None, :]
    return y + bias[None, :] if bias is not None else y


def max_safe_inner_dim(bits_x: int = 8, bits_w: int = 8, acc_bits: int = 32) -> int:
    """Largest inner dimension k for which k products of the largest magnitudes cannot overflow
    a signed accumulator with `acc_bits` bits."""
    worst = (2 ** bits_x - 1) * (2 ** (bits_w - 1))
    return (2 ** (acc_bits - 1) - 1) // worst
