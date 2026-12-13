"""Reference solutions for the chapter 14.4 exercises.

Exercise 1 (written). SAXPY, y = a*x + y, on fp32 vectors of length n: 2n FLOP (a multiply
and an add per element); it reads x and y and writes y, so 3 * 4 * n = 12n bytes. The
intensity is 2n / 12n = 1/6 FLOP/byte, about 1000 times below the A100 ridge of about
200 FLOP/byte, so it is memory-bound whatever the code does; the best possible speed is
the memory bandwidth divided by 12 bytes per element pair of FLOPs. The only way to speed
it up is to move fewer bytes (smaller dtype, or fuse it with the work around it).
"""
from __future__ import annotations

import math

from gpumodel import DTYPE_BYTES, Device, WARP_SIZE, matmul_op, sectors_touched, warp_addresses
from mixedprec import smallest_subnormal, TORCH_DTYPES

import torch


def saxpy_intensity(dtype: str = "fp32") -> float:
    """Exercise 1: FLOP per byte of y = a*x + y."""
    return 2.0 / (3 * DTYPE_BYTES[dtype])


def min_batch_for_compute_bound(device: Device, k: int, n: int, dtype: str = "fp16") -> int:
    """Exercise 2: smallest m so that an (m x k) @ (k x n) matmul is at or above the ridge.

    Intensity grows with m, so binary search works; it saturates below the ridge for very
    small k or n, in which case no m reaches it and we raise ValueError.
    """
    def ok(m: int) -> bool:
        return matmul_op(m, n, k, dtype).intensity >= device.ridge

    hi = 1
    while not ok(hi):
        hi *= 2
        if hi > 2 ** 40:
            raise ValueError("never compute-bound for these dimensions")
    lo = hi // 2 + 1 if hi > 1 else 1
    while lo < hi:
        mid = (lo + hi) // 2
        if ok(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


def coalescing_efficiency(stride_elems: int, elem_bytes: int = 4, sector: int = 32) -> float:
    """Exercise 3: useful bytes divided by bytes moved for one warp load at a given stride."""
    sectors = sectors_touched(warp_addresses(stride_elems, elem_bytes), sector)
    return (WARP_SIZE * elem_bytes) / (sectors * sector)


def tile_for_shared_memory(shared_bytes: int, dtype: str = "fp32") -> int:
    """Exercise 4: the largest power-of-two tile T with two T x T tiles fitting in shared memory.

    Two tiles (one of A, one of B) of T*T elements each need 2*T*T*bytes. Tiling cuts
    global loads by a factor T, so a bigger tile is better until it no longer fits.
    """
    b = DTYPE_BYTES[dtype]
    t = 1
    while 2 * (2 * t) ** 2 * b <= shared_bytes:
        t *= 2
    if 2 * t * t * b > shared_bytes:
        raise ValueError("not even a 1x1 tile fits")
    return t


def loss_scale_window(g_min: float, g_max: float, dtype: str = "fp16") -> tuple[int, int] | None:
    """Exercise 5: powers of two (lo, hi) of loss scales that keep every gradient usable.

    Need scale * g_min >= smallest subnormal (it must not flush to zero) and
    scale * g_max <= max finite value (it must not overflow). Returns None if no scale works.
    """
    top = float(torch.finfo(TORCH_DTYPES[dtype]).max)
    low = smallest_subnormal(dtype)
    lo = math.ceil(math.log2(low / g_min))
    hi = math.floor(math.log2(top / g_max))
    return (lo, hi) if lo <= hi else None


# Answers to the numeric questions.
# Exercise 2: for k = n = 4 the intensity of an (m x 4) @ (4 x 4) product tends to
# 2*m*16 / (b*(4m + 16 + 4m)) -> 4/b = 2 FLOP/byte (fp16) as m grows, far below the ridge,
# so no m is enough: the matrices are too small to reuse data.
# Exercise 3: stride 2 in fp32 -> 8 sectors for 128 useful bytes = 0.5. float64 at stride 1:
# 32 * 8 = 256 bytes = 8 sectors, all used -> 1.0.
# Exercise 4: 48 KB of fp32 -> T = 64 (two 64x64 tiles need 2*4096*4 = 32 KB; 128 would need
# 128 KB). Global loads fall by a factor T = 64 relative to the naive 2 n^3.
# Exercise 5: the widest range one scale supports is max / smallest subnormal =
# 65504 / 2**-24 ~ 1.1e12 (twelve orders of magnitude) in float16. For g_min = 1e-7 and
# g_max = 1.0, loss_scale_window(1e-7, 1.0) = (0, 15): any S from 2**0 to 2**15 keeps
# everything finite and nonzero. In practice choose S well above the lower end, because a
# value just above the smallest subnormal has almost no precision left.


def array_utilisation(n: int) -> float:
    """Exercise 6: n^3 useful multiply-accumulates out of n^2 cells * (3n - 2) cycles; tends to 1/3."""
    return n ** 3 / (n ** 2 * (3 * n - 2))
