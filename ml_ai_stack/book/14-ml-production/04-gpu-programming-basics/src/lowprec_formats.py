"""TF32 and the two FP8 formats (chapter 14.4): layouts, largest values, precision, and a round trip through each format by
bit masking and by explicit rounding. `torch.float8_e4m3fn` and `torch.float8_e5m2` are used as an independent check when this
PyTorch build has them."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class Fmt:
    name: str
    exp_bits: int
    man_bits: int
    bias: int
    max_finite: float
    storage_bits: int

    @property
    def precision(self) -> int:
        return self.man_bits + 1                         # with the implicit leading one

    @property
    def unit_roundoff(self) -> float:
        return 2.0 ** -self.precision

    @property
    def eps(self) -> float:
        return 2.0 ** -self.man_bits                     # spacing of the numbers just above 1

    @property
    def min_normal(self) -> float:
        return 2.0 ** (1 - self.bias)

    @property
    def min_subnormal(self) -> float:
        return 2.0 ** (1 - self.bias - self.man_bits)


def _ieee_max(exp_bits: int, man_bits: int, bias: int) -> float:
    """Largest finite value when the top exponent code is reserved for inf/NaN: (2 - 2^-m) * 2^(emax), emax = 2^e - 2 - bias."""
    return (2 - 2.0 ** -man_bits) * 2.0 ** ((2 ** exp_bits - 2) - bias)


TF32 = Fmt("tf32", 8, 10, 127, _ieee_max(8, 10, 127), 32)
# E4M3 as used for deep learning (the "fn" variant): no infinities, and only one mantissa pattern of the top exponent is NaN,
# so the top exponent code is usable for numbers: the largest is (1 + 6/8) * 2^8 = 448.
E4M3 = Fmt("fp8 e4m3", 4, 3, 7, (2 - 2.0 ** -2) * 2.0 ** 8, 8)
E5M2 = Fmt("fp8 e5m2", 5, 2, 15, _ieee_max(5, 2, 15), 8)
FORMATS = {f.name: f for f in (TF32, E4M3, E5M2)}


def round_mantissa(x: torch.Tensor, keep_bits: int) -> torch.Tensor:
    """Round float32 values to `keep_bits` mantissa bits by bit masking (round to nearest, ties to even). Valid while the
    exponent stays in range; TF32 is exactly this with keep_bits = 10."""
    drop = 23 - keep_bits
    b = x.to(torch.float32).view(torch.int32).clone()
    b = b + ((1 << (drop - 1)) - 1) + ((b >> drop) & 1)          # rounding increment, ties to even
    b = b & ~((1 << drop) - 1)                                   # clear the dropped bits
    return b.view(torch.float32)


def quantize(x: torch.Tensor, fmt: Fmt) -> torch.Tensor:
    """Round to the nearest value representable in `fmt`: the spacing is 2^(e - m) in the binade of x, and fixed at the
    subnormal spacing below the smallest normal. Out-of-range values saturate at the largest finite value."""
    x64 = x.to(torch.float64)
    mag = x64.abs()
    e = torch.floor(torch.log2(torch.where(mag > 0, mag, torch.ones_like(mag))))
    e = torch.clamp(e, min=1 - fmt.bias)
    step = 2.0 ** (e - fmt.man_bits)
    q = torch.round(mag / step) * step                             # torch.round is round-half-to-even
    q = torch.clamp(q, max=fmt.max_finite)
    return (torch.sign(x64) * q).to(torch.float32)


def torch_dtype(fmt: Fmt):
    return {"fp8 e4m3": getattr(torch, "float8_e4m3fn", None), "fp8 e5m2": getattr(torch, "float8_e5m2", None)}.get(fmt.name)


def roundtrip_with_torch(x: torch.Tensor, fmt: Fmt) -> torch.Tensor | None:
    dt = torch_dtype(fmt)
    return None if dt is None else x.to(dt).to(torch.float32)


def emulated_matmul(a: torch.Tensor, b: torch.Tensor, fmt: Fmt | str) -> torch.Tensor:
    """Matrix product with the inputs rounded to `fmt` and the accumulation in float32, which is what tensor cores do."""
    if isinstance(fmt, str):
        dt = {"fp16": torch.float16, "bf16": torch.bfloat16}[fmt]
        return a.to(dt).to(torch.float32) @ b.to(dt).to(torch.float32)
    return quantize(a, fmt) @ quantize(b, fmt)


def scaled_quantize(x: torch.Tensor, fmt: Fmt) -> tuple[torch.Tensor, float]:
    """Per-tensor scaling: multiply so that the largest magnitude lands at the top of the range, round, and divide back. This
    is how FP8 training keeps small tensors out of the subnormal range."""
    s = fmt.max_finite / float(x.abs().max())
    return quantize(x * s, fmt) / s, s
