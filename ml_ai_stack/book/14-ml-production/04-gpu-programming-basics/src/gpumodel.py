"""Performance models for GPU programming, runnable on a CPU (chapter 14.4).

Nothing here touches a GPU. It holds the arithmetic you do on paper before writing a
kernel: arithmetic intensity, the roofline bound, memory transactions, tiling traffic,
and a tiny emulator of the CUDA thread-index model.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

DTYPE_BYTES = {"fp32": 4, "fp16": 2, "bf16": 2, "int8": 1}
WARP_SIZE = 32   # threads that execute together on NVIDIA GPUs


@dataclass(frozen=True)
class Device:
    """Two numbers describe a device in the roofline model."""
    name: str
    peak_flops: float       # FLOP per second at the precision you use
    bandwidth: float        # bytes per second to main memory

    @property
    def ridge(self) -> float:
        """Arithmetic intensity (FLOP/byte) where compute and memory limits meet."""
        return self.peak_flops / self.bandwidth

    def attainable(self, intensity: float) -> float:
        """Roofline: the best FLOP/s a kernel of this intensity can reach."""
        return min(self.peak_flops, self.bandwidth * intensity)

    def bound(self, intensity: float) -> str:
        return "memory" if intensity < self.ridge else "compute"

    def time_lower_bound(self, flops: float, bytes_moved: float) -> float:
        """Seconds no implementation can beat: the slower of compute and traffic."""
        return max(flops / self.peak_flops, bytes_moved / self.bandwidth)


# Approximate public datasheet figures for an NVIDIA A100 40 GB (dense BF16/FP16 tensor
# cores, HBM2). Treat them as round numbers for the arithmetic, not as a benchmark.
A100_BF16 = Device("A100-40GB bf16 tensor", 312e12, 1.555e12)


@dataclass(frozen=True)
class Op:
    """Work and traffic of one kernel."""
    name: str
    flops: float
    bytes: float

    @property
    def intensity(self) -> float:
        return self.flops / self.bytes


def matmul_op(m: int, n: int, k: int, dtype: str = "fp16") -> Op:
    """C[m,n] = A[m,k] @ B[k,n]: 2mnk FLOP; each matrix read or written once."""
    b = DTYPE_BYTES[dtype]
    return Op(f"matmul {m}x{k}x{n}", 2.0 * m * n * k, b * (m * k + k * n + m * n))


def elementwise_op(n: int, flops_per_elem: float, n_inputs: int = 1, dtype: str = "fp16",
                   name: str = "elementwise") -> Op:
    """Out[i] = f(in_1[i], ...): reads n_inputs tensors, writes one."""
    b = DTYPE_BYTES[dtype]
    return Op(name, flops_per_elem * n, b * n * (n_inputs + 1))


def attention_scores_op(seq: int, head_dim: int, dtype: str = "fp16") -> Op:
    """S = Q K^T for one head, with the seq x seq matrix S written to memory."""
    b = DTYPE_BYTES[dtype]
    return Op(f"QK^T L={seq} d={head_dim}", 2.0 * seq * seq * head_dim,
              b * (2 * seq * head_dim + seq * seq))


def decode_tokens_per_second(device: Device, n_params: float, dtype: str = "fp16") -> float:
    """Upper bound on batch-1 token generation: every weight is read once per token."""
    return device.bandwidth / (n_params * DTYPE_BYTES[dtype])


def fusion_traffic(n: int, n_stages: int, dtype: str = "fp16") -> tuple[int, int]:
    """Bytes moved by a chain of n_stages elementwise ops on one tensor.

    Unfused: every stage reads its input from memory and writes its output back.
    Fused: one read of the input and one write of the final result.
    """
    b = DTYPE_BYTES[dtype]
    return 2 * n_stages * n * b, 2 * n * b


# --- the CUDA thread-index model, emulated -------------------------------------------

def launch_config(n: int, block: int) -> int:
    """Number of blocks so that grid * block >= n."""
    return math.ceil(n / block)


def warps_per_block(block: int) -> int:
    return math.ceil(block / WARP_SIZE)


def emulate_launch(kernel: Callable[..., None], grid: int, block: int, *args) -> None:
    """Run kernel(block_idx, thread_idx, block_dim, grid_dim, *args) for every thread.

    A real GPU runs these in parallel in no guaranteed order; here they run one after
    another, which is enough to check the index arithmetic.
    """
    for bi in range(grid):
        for ti in range(block):
            kernel(bi, ti, block, grid, *args)


def vector_add_kernel(bi: int, ti: int, bdim: int, gdim: int, x, y, out) -> None:
    i = bi * bdim + ti            # global index: blockIdx.x * blockDim.x + threadIdx.x
    if i < len(out):              # the guard: the last block may hang over the end
        out[i] = x[i] + y[i]


def grid_stride_kernel(bi: int, ti: int, bdim: int, gdim: int, x, out) -> None:
    """Each thread handles elements i, i + stride, i + 2*stride, ... so any grid works."""
    i = bi * bdim + ti
    stride = bdim * gdim
    while i < len(out):
        out[i] = 2.0 * x[i]
        i += stride


def sectors_touched(byte_addresses: Sequence[int], sector: int = 32) -> int:
    """Distinct memory sectors a warp's accesses fall into (simplified coalescing model).

    Recent NVIDIA GPUs move global memory in 32-byte sectors; a warp load costs about
    one transaction per distinct sector. Real hardware has more rules; this is the idea.
    """
    return len({a // sector for a in byte_addresses})


def warp_addresses(stride_elems: int, elem_bytes: int = 4, base: int = 0) -> list[int]:
    """Byte addresses read by 32 threads where thread t reads element t * stride."""
    return [base + t * stride_elems * elem_bytes for t in range(WARP_SIZE)]


# --- tiling ---------------------------------------------------------------------------

def naive_matmul_loads(n: int) -> int:
    """Elements loaded from 'global memory' when every C[i,j] reads a row and a column."""
    return 2 * n ** 3


def blocked_matmul(A: np.ndarray, B: np.ndarray, tile: int) -> tuple[np.ndarray, int]:
    """C = A @ B computed tile by tile; returns (C, elements loaded from 'global memory').

    Each C tile accumulates over k-tiles; one A tile and one B tile are loaded per step
    (the GPU would keep them in shared memory and reuse each element `tile` times).
    """
    n = A.shape[0]
    assert A.shape == B.shape == (n, n) and n % tile == 0
    C = np.zeros((n, n), dtype=A.dtype)
    loads = 0
    for i in range(0, n, tile):
        for j in range(0, n, tile):
            acc = np.zeros((tile, tile), dtype=A.dtype)
            for k in range(0, n, tile):
                a = A[i:i + tile, k:k + tile]
                b = B[k:k + tile, j:j + tile]
                loads += a.size + b.size
                acc += a @ b
            C[i:i + tile, j:j + tile] = acc
    return C, loads
