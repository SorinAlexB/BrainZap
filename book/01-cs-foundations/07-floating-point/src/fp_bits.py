"""Floating-point formats and numerically careful functions, for chapter 1.7."""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


@dataclass(frozen=True)
class Format:
    name: str
    exp_bits: int
    frac_bits: int

    @property
    def bias(self) -> int:
        return 2 ** (self.exp_bits - 1) - 1

    @property
    def total_bits(self) -> int:
        return 1 + self.exp_bits + self.frac_bits

    @property
    def epsilon(self) -> float:
        """Gap between 1.0 and the next representable number: 2^-frac_bits."""
        return 2.0 ** -self.frac_bits

    @property
    def max_value(self) -> float:
        """Largest finite number: (2 - 2^-frac_bits) * 2^bias."""
        return (2 - 2.0 ** -self.frac_bits) * 2.0 ** self.bias

    @property
    def min_normal(self) -> float:
        """Smallest positive normal number: 2^(1 - bias)."""
        return 2.0 ** (1 - self.bias)


FLOAT64 = Format("float64", 11, 52)
FLOAT32 = Format("float32", 8, 23)
FLOAT16 = Format("float16", 5, 10)
BFLOAT16 = Format("bfloat16", 8, 7)
FORMATS = {f.name: f for f in (FLOAT64, FLOAT32, FLOAT16, BFLOAT16)}


def float_to_bits(x: float, fmt: Format) -> int:
    """The bit pattern (as an unsigned int) of x rounded to `fmt` (round to nearest even).

    For bfloat16 a float64 input is rounded twice (float64 -> float32 -> bfloat16),
    exactly as frameworks do when they cast float32 tensors; a direct round can
    differ in rare halfway cases.
    """
    if fmt is FLOAT64:
        return struct.unpack(">Q", struct.pack(">d", x))[0]
    if fmt in (FLOAT32, FLOAT16):
        # NumPy rounds to nearest even and turns too-large values into inf.
        dtype, utype = (np.float32, np.uint32) if fmt is FLOAT32 else (np.float16, np.uint16)
        with np.errstate(over="ignore"):
            return int(np.array(x, dtype=dtype).view(utype))
    if fmt is BFLOAT16:
        # bfloat16 is the top half of float32. Round the float32 bits to nearest,
        # ties to even, by adding 0x7FFF plus the lowest kept bit, then dropping 16 bits.
        b32 = float_to_bits(x, FLOAT32)
        if math.isnan(x):
            return (b32 >> 16) | 0x40          # keep it a NaN
        return ((b32 + 0x7FFF + ((b32 >> 16) & 1)) >> 16) & 0xFFFF
    raise ValueError(f"unknown format {fmt}")


def split_bits(bits: int, fmt: Format) -> tuple[int, int, int]:
    """(sign, biased exponent, fraction) fields of a bit pattern."""
    frac = bits & (2**fmt.frac_bits - 1)
    exp = (bits >> fmt.frac_bits) & (2**fmt.exp_bits - 1)
    sign = bits >> (fmt.exp_bits + fmt.frac_bits)
    return sign, exp, frac


def bits_to_float(bits: int, fmt: Format) -> float:
    """Decode a bit pattern by the IEEE 754 rules (normal, subnormal, inf, NaN)."""
    sign, exp, frac = split_bits(bits, fmt)
    s = -1.0 if sign else 1.0
    if exp == 2**fmt.exp_bits - 1:                     # all ones: inf or NaN
        return s * math.inf if frac == 0 else math.nan
    if exp == 0:                                       # subnormal (or zero): no hidden 1
        return s * (frac / 2**fmt.frac_bits) * 2.0 ** (1 - fmt.bias)
    return s * (1 + frac / 2**fmt.frac_bits) * 2.0 ** (exp - fmt.bias)


def round_to(x: float, fmt: Format) -> float:
    """x rounded to the nearest number representable in `fmt`."""
    return bits_to_float(float_to_bits(x, fmt), fmt)


def describe(x: float, fmt: Format) -> str:
    """Show the sign | exponent | fraction fields and the decoded value."""
    bits = float_to_bits(x, fmt)
    s = format(bits, f"0{fmt.total_bits}b")
    e_end = 1 + fmt.exp_bits
    sign, exp, frac = split_bits(bits, fmt)
    return (f"{fmt.name:>8}: {s[0]} {s[1:e_end]} {s[e_end:]}  "
            f"exponent {exp} - {fmt.bias} = {exp - fmt.bias:>4}  value {bits_to_float(bits, fmt)!r}")


def machine_epsilon() -> float:
    """Halve eps until 1 + eps/2 rounds to 1 (in float64)."""
    eps = 1.0
    while 1.0 + eps / 2 != 1.0:
        eps /= 2
    return eps


def kahan_sum(xs: Iterable[float]) -> float:
    """Compensated summation: carry the rounding error of each addition forward."""
    total = 0.0
    c = 0.0                       # running compensation for lost low-order bits
    for x in xs:
        y = x - c
        t = total + y
        c = (t - total) - y       # what got rounded away when adding y
        total = t
    return total


def one_minus_cos_naive(x: float) -> float:
    """(1 - cos x) / x^2, computed directly: cancels catastrophically for small x."""
    return (1 - math.cos(x)) / x**2


def one_minus_cos_stable(x: float) -> float:
    """Same function via 1 - cos x = 2 sin^2(x/2): no subtraction of close numbers."""
    return 2 * math.sin(x / 2) ** 2 / x**2


def logsumexp_naive(xs: Sequence[float]) -> float:
    """log(sum(exp(x))) computed directly: overflows for large x."""
    return math.log(sum(math.exp(x) for x in xs))


def logsumexp(xs: Sequence[float]) -> float:
    """Stable log-sum-exp: m + log(sum(exp(x - m))) with m = max(x)."""
    m = max(xs)
    if math.isinf(m):
        return m
    return m + math.log(sum(math.exp(x - m) for x in xs))


def softmax(xs: Sequence[float]) -> list[float]:
    """Stable softmax: exp(x - logsumexp(x))."""
    lse = logsumexp(xs)
    return [math.exp(x - lse) for x in xs]
