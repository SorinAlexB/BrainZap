"""Reference solutions for the chapter 14.7 exercises."""
from __future__ import annotations

import numpy as np

from edge_model import accuracy
from quantize_scratch import choose_qparams, dequantize, fake_quant, quantize


def max_rounding_error(xmin: float, xmax: float, bits: int = 8, symmetric: bool = True) -> float:
    """Exercise 1: for values inside [xmin, xmax], |x - dequant(quant(x))| <= scale / 2.

    Rounding to the nearest code moves a value by at most half a step. Values outside the range
    are clipped and can have a larger error, which is why the range choice matters.
    """
    return choose_qparams(xmin, xmax, bits, symmetric).scale / 2


def best_clip_percentile(x: np.ndarray, candidates=(100.0, 99.99, 99.9, 99.0, 95.0), bits: int = 8) -> float:
    """Exercise 2: the clipping percentile with the smallest total mean squared error.

    For each candidate, take the central `pct` percent of the data as the range, quantize
    (values outside are clipped) and measure MSE against the original, clipping error included.
    A narrower range means a smaller step for the bulk but a larger error for the clipped tails;
    the best trade moves towards narrower ranges as the bit width falls (for 100,000 standard
    normal values: 99.99 at 8 bits, 99.9 at 6 bits, 99 at 4 bits).
    """
    best, best_mse = candidates[0], float("inf")
    for pct in candidates:
        lo = (100 - pct) / 2
        qp = choose_qparams(float(np.percentile(x, lo)), float(np.percentile(x, 100 - lo)), bits, symmetric=False)
        mse = float(((dequantize(quantize(x, qp), qp) - x) ** 2).mean())
        if mse < best_mse:
            best, best_mse = pct, mse
    return best


def model_size_bytes(layer_shapes: list[tuple[int, int]], weight_bits: int, per_channel: bool = True) -> int:
    """Exercise 3: bytes of a quantized MLP: packed weight codes, float32 scales, float32 biases.

    layer_shapes are (out, in). Scales: one per output row if per_channel else one per layer.
    Biases stay in float32 (they are added to int32 accumulators in real runtimes).
    """
    total = 0
    for out, inp in layer_shapes:
        total += -(-out * inp * weight_bits // 8)            # ceil of packed bits
        total += 4 * (out if per_channel else 1)
        total += 4 * out
    return total


def quantize_multiplier(m: float) -> tuple[int, int]:
    """Exercise 4a: write 0 < m < 1 as m ~ m0 * 2**-(31 + shift) with m0 an int in [2**30, 2**31)."""
    if not 0 < m < 1:
        raise ValueError("multiplier must be in (0, 1)")
    shift = 0
    while m < 0.5:
        m *= 2
        shift += 1
    m0 = int(round(m * 2 ** 31))
    if m0 == 2 ** 31:                      # rounding pushed it to 1.0
        m0 //= 2
        shift -= 1
    return m0, shift


def fixed_point_requant(acc: np.ndarray, m0: int, shift: int) -> np.ndarray:
    """Exercise 4b: round(acc * m) using integers only: (acc * m0 + half) >> (31 + shift).

    acc is an int32 accumulator; the product needs 64 bits. This is how integer-only runtimes
    move from the int32 accumulator back to an 8-bit activation without any floating point.
    """
    total_shift = 31 + shift
    prod = acc.astype(np.int64) * m0
    return (prod + (1 << (total_shift - 1))) >> total_shift


def layer_sensitivity(layers, X, y, bits: int) -> dict[int, float]:
    """Exercise 5: accuracy when only layer i has its weights quantized to `bits` (per row)."""
    out = {}
    for i in range(len(layers)):
        q = [(fake_quant(W, bits, per_channel=True) if j == i else W, b) for j, (W, b) in enumerate(layers)]
        out[i] = accuracy(q, X, y)
    return out


# Answers to the questions.
# Exercise 1: values outside [xmin, xmax] are clipped to the nearest end code, so their error is
#   the distance to the range end, which is unbounded.
# Exercise 2: the best percentile falls as bits fall because the step size s ~ range / 2^b grows
#   as bits shrink, so the rounding error of the bulk dominates and a narrower range pays for the
#   clipped tails (8 bits: 99.99, 4 bits: 99).
# Exercise 4: the integer result equals round-half-up of the exact product except for values
#   within about 2^-7 of a tie (acc up to 2^24 times a multiplier rounded to 31 bits), so a small
#   share of results is off by exactly 1 and none by more.
# Exercise 5: see the README run; the small final layer (10 x 64) has the fewest weights per
#   output and each logit depends directly on its quantization, and in many networks the first and
#   last layers are the most sensitive. Measure it, as the answer depends on the model.


def breakeven_calls(eager_ms, compiled_ms, first_call_s):
    """Exercise 6. Compiling costs first_call_s once (its own call is not counted separately) and saves
    (eager_ms - compiled_ms) per call: break-even at n = first_call_s * 1000 / (eager_ms - compiled_ms), rounded up.
    Step 10 (0.037 ms vs 0.056 ms): None, it never pays. Eager 12 ms, compiled 8 ms, 40 s: 10,000 calls."""
    import math
    if compiled_ms >= eager_ms:
        return None
    return math.ceil(first_call_s * 1000 / (eager_ms - compiled_ms))
