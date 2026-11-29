# 14.4 GPU programming basics: CUDA and Triton concepts

> Track: **Deep** · Time: ~80 min · Prerequisites: [1.7 Floating point and numerical precision](../../01-cs-foundations/07-floating-point/README.md), [8.5 PyTorch essentials](../../08-deep-learning-core/05-pytorch-essentials/README.md), [14.1 Reproducibility](../01-reproducibility/README.md)
>
> You will be able to: explain the CUDA execution and memory model, decide from FLOPs and bytes whether an operation is memory-bound or compute-bound with the roofline model, estimate what kernel fusion and tiling save, and show on a CPU how float16 and bfloat16 round, accumulate and underflow, and how loss scaling and fp32 master weights repair that.

**Origin.** NVIDIA released CUDA in 2007, letting programmers write general-purpose code for GPUs in an extended C (C++ support came later) with a thread, block and grid model. The roofline model, which bounds performance by the lower of a compute ceiling and a memory-bandwidth slope, is due to [Williams, Waterman and Patterson (2009)](#references). Triton, a Python-embedded language that expresses a kernel as operations on tiles of data, is described in [Tillet, Kung and Cox (2019)](#references). Training in 16-bit formats with an fp32 master copy of the weights and loss scaling is from [Micikevicius et al. (2018)](#references); the bfloat16 format and its use in training are studied in [Kalamkar et al. (2019)](#references).

## Why this matters

A transformer on a GPU spends most of its time in a handful of kernels. Whether a kernel takes 20 microseconds or 200 depends far less on how clever the arithmetic is than on how many bytes it moves, because a modern GPU can do hundreds of floating-point operations in the time it takes to fetch one byte from main memory. If you cannot do that arithmetic, you cannot tell why a model is slow, why generating text one token at a time is limited by memory bandwidth, why FlashAttention helps, or why training diverges in float16 and not in bfloat16. This chapter gives you the arithmetic. It needs no GPU: the models are formulas, and the numerics run on a CPU.

## Intuition

A GPU is many small processors (streaming multiprocessors, SMs) that each run thousands of threads, fed by a large but slow main memory. Two facts shape every kernel.

**Work is organised as a grid of blocks of threads.** You write the code one thread runs. A launch creates a *grid* of *blocks*, each with the same number of *threads*; every thread learns its place from `blockIdx`, `blockDim` and `threadIdx` and picks its own element of the data. The hardware assigns blocks to SMs and runs the threads of a block in groups of 32 called *warps*. A warp executes one instruction at a time for all 32 threads (a single-instruction, multiple-thread model), so if the threads of a warp take different branches, the branches run one after another. Threads in one block can cooperate through fast shared memory and `__syncthreads()`; in the basic model, different blocks cannot synchronise inside a kernel.

**Memory is a hierarchy, and the cheap levels are tiny.**

| Level | Scope | Size (order of magnitude, recent data-centre GPUs) | Speed |
| --- | --- | --- | --- |
| Registers | one thread | a few hundred KB per SM in total | fastest |
| Shared memory / L1 | one block / one SM | tens to a couple of hundred KB per SM | very fast, you manage shared memory |
| L2 cache | all SMs | tens of MB | fast |
| Global memory (HBM) | everything, persists between kernels | tens to a couple of hundred GB | slowest; about 1.5 TB/s (A100 40 GB) to 8 TB/s (B200) |

A kernel is fast when it loads each value from global memory once, does as much work on it as it can in registers and shared memory, and writes the result once. Most of GPU performance engineering is the art of moving fewer bytes. The memory figures are device-dependent and move quickly. As of 2025 NVIDIA datasheets: A100 40 GB, 1,555 GB/s; H200, 141 GB at 4.8 TB/s; B200, up to 192 GB at about 8 TB/s ([NVIDIA datasheets](#references)). The worked examples below use the A100 40 GB because its numbers are simple and its datasheet is stable.

```mermaid
flowchart TB
    G[Grid: all blocks of one launch] --> B1[Block 0]
    G --> B2[Block 1]
    G --> B3[Block ...]
    B1 --> W1[Warp 0: threads 0-31]
    B1 --> W2[Warp 1: threads 32-63]
    B1 --> S[(Shared memory of this block)]
    W1 --> R[(Registers per thread)]
    B1 --> M[(Global memory HBM)]
```

## The idea, precisely

### Arithmetic intensity and the roofline

For a kernel that performs F floating-point operations and moves B bytes to and from global memory, define its **arithmetic intensity**

```text
I = F / B        (FLOP per byte)
```

A device is described, to first order, by two numbers: its peak compute rate P (FLOP/s) and its memory bandwidth W (bytes/s). The kernel cannot finish faster than either limit allows:

```text
time  >=  max( F / P ,  B / W )
attainable FLOP/s  =  F / time  <=  min( P ,  W * I )
```

Plotted against I on log axes, `min(P, W·I)` is a slanted line (memory-limited) that flattens at height P (compute-limited): the **roofline**. The two meet at the **ridge point** `I* = P / W`. A kernel with I < I* is *memory-bound*: making the arithmetic faster does nothing, only moving fewer bytes helps. A kernel with I > I* is *compute-bound*. This is a bound, not a prediction: real kernels sit below the roof because of launch overhead, imperfect access patterns and so on.

Intensity of common operations, with b the bytes per element:

```text
elementwise y = f(x)     F = c·n,  B = 2·n·b                I = c / (2b)           tiny
matmul C = A·B  (m×k)(k×n)   F = 2mnk,  B = b(mk + kn + mn)   I grows with the sizes
matrix-vector (m = 1)    F ≈ 2kn,  B ≈ b·kn                 I ≈ 2 / b  = 1 for b = 2
```

Matrix multiplication reuses every loaded value many times, so its intensity can be high; elementwise operations touch each value once, so theirs is always low, whatever the hardware.

### Coalescing and tiling

Global memory is served in aligned chunks (32-byte sectors on recent NVIDIA GPUs). When the 32 threads of a warp read 32 consecutive 4-byte floats, they touch 128 bytes, 4 sectors, and every byte fetched is used. If thread t instead reads element 32·t, each thread lands in a different sector: 32 sectors fetched to use 4 bytes each. The hardware rules are more detailed than this, but the lesson holds: neighbouring threads should access neighbouring addresses.

Tiling attacks the intensity of matmul. A naive kernel computing one output C[i,j] per thread loads a row of A and a column of B from global memory, 2n values, so n² outputs load 2n³ elements in total. Split C into T×T tiles. One block computes one tile: for each of the n/T steps along k it loads one T×T tile of A and one of B into shared memory (2T² elements), after which each loaded element is reused T times by the threads of the block. Loads per C tile are (n/T)·2T² = 2nT, and there are (n/T)² tiles:

```text
global loads, naive:   2 n³
global loads, tiled:   (n/T)² · 2nT = 2 n³ / T
```

Traffic falls by exactly the tile size T, limited by how large two tiles can be in shared memory (2T²b bytes).

### Fusion

Frameworks launch one kernel per operation. For `y = gelu(a·x + b)` that is three kernels (multiply, add, gelu), each reading its input from global memory and writing its output back. With s stages on n elements:

```text
unfused traffic = 2 · s · n · b        fused traffic = 2 · n · b
```

A fused kernel reads x once, does all s stages in registers, and writes y once, so for memory-bound chains the speed-up is up to s. That is the idea behind compilers such as `torch.compile` and the older TorchScript and XLA fusion, and behind FlashAttention, which avoids writing the L×L attention matrix to global memory ([Dao et al. 2022](#references)).

### Floating-point formats for training

A binary format with p significant bits (counting the implicit leading 1) rounds any value in its range with relative error at most the **unit roundoff** u = 2⁻ᵖ. Two 16-bit formats are common:

| Format | Sign / exponent / stored fraction | p | u | Largest finite | Smallest positive subnormal |
| --- | --- | --- | --- | --- | --- |
| float32 | 1 / 8 / 23 | 24 | 2⁻²⁴ ≈ 6.0e-8 | ≈ 3.4e38 | 2⁻¹⁴⁹ ≈ 1.4e-45 |
| float16 | 1 / 5 / 10 | 11 | 2⁻¹¹ ≈ 4.9e-4 | 65504 | 2⁻²⁴ ≈ 6.0e-8 |
| bfloat16 | 1 / 8 / 7 | 8 | 2⁻⁸ ≈ 3.9e-3 | ≈ 3.4e38 | 2⁻¹³³ ≈ 9.2e-41 |

float16 has more precision but a narrow range, so small gradients underflow to zero and large activations overflow to infinity. bfloat16 keeps float32's exponent range but has only 8 bits of precision, so it rarely overflows or underflows and is much coarser. Three standard remedies combine them with float32:

1. **Accumulate in float32.** A long sum in a 16-bit accumulator stops growing once the running total is so large that the next term is below half the spacing of the format.
2. **Keep master weights in float32.** An update of size 1e-4 to a weight near 1 is below float16's resolution at 1 (spacing 2⁻¹⁰ ≈ 9.8e-4) and vanishes.
3. **Scale the loss (float16).** Multiply the loss by S before backpropagation so gradients are S times larger and clear the underflow threshold, then divide the gradients by S before the update. If any gradient is inf or NaN, skip the step and reduce S; after a run of clean steps, increase S.

## Build it

The code is in [`src/gpumodel.py`](src/gpumodel.py) (performance models, a CUDA index emulator, tiling) and [`src/mixedprec.py`](src/mixedprec.py) (16-bit numerics, a loss scaler).

### Step 1: the roofline of a real device

The device is an NVIDIA A100 40 GB with round datasheet numbers: about 312 TFLOP/s of dense BF16 tensor-core compute and 1.555 TB/s of memory bandwidth (as published by NVIDIA; the point is the method, so substitute the figures for your hardware).

```python
from gpumodel import A100_BF16, matmul_op, elementwise_op, attention_scores_op

dev = A100_BF16
print(f"ridge point: {dev.ridge:.1f} FLOP/byte")
ops = [
    matmul_op(4096, 4096, 4096),
    matmul_op(256, 4096, 4096),
    matmul_op(1, 4096, 4096),
    elementwise_op(100_000_000, 8, name="gelu, 1e8 elements"),
    attention_scores_op(4096, 64),
]
print(f"{'op':<24}{'GFLOP':>9}{'MB':>9}{'FLOP/B':>9}  bound   time >= (us)")
for op in ops:
    t = dev.time_lower_bound(op.flops, op.bytes) * 1e6
    print(f"{op.name:<24}{op.flops/1e9:>9.2f}{op.bytes/1e6:>9.1f}{op.intensity:>9.1f}  {dev.bound(op.intensity):<8}{t:>8.1f}")
```

Expected output:

```text
ridge point: 200.6 FLOP/byte
op                          GFLOP       MB   FLOP/B  bound   time >= (us)
matmul 4096x4096x4096      137.44    100.7   1365.3  compute    440.5
matmul 256x4096x4096         8.59     37.7    227.6  compute     27.5
matmul 1x4096x4096           0.03     33.6      1.0  memory      21.6
gelu, 1e8 elements           0.80    400.0      2.0  memory     257.2
QK^T L=4096 d=64             2.15     34.6     62.1  memory      22.3
```

Check one row by hand. A 4096³ matmul in 2-byte elements: F = 2·4096³ = 1.374e11 FLOP; B = 2·3·4096² = 1.007e8 bytes; I = 1365 FLOP/byte, far above the ridge, so the time bound is F/P = 1.374e11 / 3.12e14 = 440.5 microseconds. The matrix-vector product with m = 1 has I = 1.0: the GPU spends its time waiting for 33.6 MB of weights, 21.6 microseconds at 1.555 TB/s, and uses under 1 percent of its arithmetic units. The attention-score matmul with L = 4096 and head dimension 64 has I = 62 because writing the 4096×4096 score matrix dominates the bytes.

### Step 2: why token generation is memory-bound

Generating one token with batch size 1 multiplies each weight matrix by a single vector: every parameter is read once and used for 2 FLOPs, I ≈ 1. The time per token is therefore at least the bytes of weights divided by the bandwidth. Batching m requests turns the matrix-vector product into an (m×k)@(k×n) product with I ≈ m, so you need about `ridge` requests in flight to become compute-bound.

```python
from gpumodel import decode_tokens_per_second

for dtype in ("fp16", "int8"):
    print(f"7B parameters in {dtype}: at most {decode_tokens_per_second(dev, 7e9, dtype):.0f} tokens/s at batch 1")

print("batch  FLOP/byte  bound")
for m in (1, 16, 64, 128, 256):
    op = matmul_op(m, 4096, 4096, "fp16")
    print(f"{m:>5}  {op.intensity:>9.1f}  {dev.bound(op.intensity)}")
```

Expected output:

```text
7B parameters in fp16: at most 111 tokens/s at batch 1
7B parameters in int8: at most 222 tokens/s at batch 1
batch  FLOP/byte  bound
    1        1.0  memory
   16       15.9  memory
   64       62.1  memory
  128      120.5  memory
  256      227.6  compute
```

At 14 GB of fp16 weights, 1.555e12 / 14e9 = 111 tokens per second is a hard ceiling for batch 1, and halving the bytes with int8 doubles it. This is why quantization ([14.7](../07-edge-deployment/README.md)) speeds up generation, and why servers batch requests ([14.6](../06-model-serving/README.md)). Batch 256 is the first row above the ridge (200.6).

### Step 3: the thread-index model, emulated

We cannot run CUDA here, but the index arithmetic is plain Python. `emulate_launch` calls a kernel function once for every (block, thread) pair, which is what a GPU does in parallel.

```python
import numpy as np
from gpumodel import (emulate_launch, grid_stride_kernel, launch_config, vector_add_kernel,
                      warps_per_block)

n, block = 1000, 256
grid = launch_config(n, block)
print(f"grid={grid} blocks of {block} threads = {grid * block} threads for {n} elements; "
      f"{grid * block - n} threads fail the i < n guard; {warps_per_block(block)} warps per block")

rng = np.random.default_rng(0)
x, y = rng.normal(size=n), rng.normal(size=n)
out = np.zeros(n)
emulate_launch(vector_add_kernel, grid, block, x, y, out)
print("vector add correct:", np.allclose(out, x + y))

out2 = np.zeros(n)
emulate_launch(grid_stride_kernel, 2, 32, x, out2)      # 64 threads for 1000 elements
print("grid-stride loop correct with only 64 threads:", np.allclose(out2, 2 * x))
```

Expected output:

```text
grid=4 blocks of 256 threads = 1024 threads for 1000 elements; 24 threads fail the i < n guard; 8 warps per block
vector add correct: True
grid-stride loop correct with only 64 threads: True
```

The guard `if i < n` matters because the last block hangs over the end of the array. The grid-stride pattern lets a fixed-size grid process any array length: each thread handles elements i, i + stride, i + 2·stride, and so on, where stride is the total number of threads.

### Step 4: coalescing, counted

```python
from gpumodel import sectors_touched, warp_addresses

print("stride  sectors per warp load  useful bytes / fetched bytes")
for stride in (1, 2, 4, 8, 32):
    s = sectors_touched(warp_addresses(stride))
    print(f"{stride:>6}  {s:>21}  {128 / (s * 32):>10.3f}")
```

Expected output:

```text
stride  sectors per warp load  useful bytes / fetched bytes
     1                      4       1.000
     2                      8       0.500
     4                     16       0.250
     8                     32       0.125
    32                     32       0.125
```

Stride 1 uses every fetched byte. At stride 8 or more each thread needs its own sector and only 4 of 32 fetched bytes are used, an 8-fold waste of bandwidth. A matrix stored row-major and read down a column behaves like a large stride, which is the usual reason a transpose-like kernel is slow and why tiled transposes stage data through shared memory.

### Step 5: tiling, measured by counting loads

```python
from gpumodel import blocked_matmul, naive_matmul_loads

n = 64
rng = np.random.default_rng(1)
A, B = rng.normal(size=(n, n)), rng.normal(size=(n, n))
print(f"naive loads: {naive_matmul_loads(n):,}")
for tile in (4, 8, 16, 32):
    C, loads = blocked_matmul(A, B, tile)
    assert np.allclose(C, A @ B)
    smem_kb = 2 * tile * tile * 4 / 1024
    print(f"tile {tile:>2}: loads {loads:>9,}  = naive / {naive_matmul_loads(n) // loads:<2}  shared memory per block {smem_kb:5.1f} KB (fp32)")
```

Expected output:

```text
naive loads: 524,288
tile  4: loads   131,072  = naive / 4   shared memory per block   0.1 KB (fp32)
tile  8: loads    65,536  = naive / 8   shared memory per block   0.5 KB (fp32)
tile 16: loads    32,768  = naive / 16  shared memory per block   2.0 KB (fp32)
tile 32: loads    16,384  = naive / 32  shared memory per block   8.0 KB (fp32)
```

The loads fall exactly as 2n³/T and the result still equals `A @ B`. A real kernel picks T as large as shared memory and register limits allow; a T = 32 fp32 tile pair needs 8 KB, a T = 64 pair 32 KB.

### Step 6: fusion, by the numbers

```python
from gpumodel import fusion_traffic

n = 100_000_000
for stages in (1, 3, 6):
    un, fu = fusion_traffic(n, stages, "fp16")
    t_un, t_fu = un / dev.bandwidth * 1e6, fu / dev.bandwidth * 1e6
    print(f"{stages} stages, {n:,} fp16 elements: unfused {un/1e9:.1f} GB ({t_un:.0f} us), fused {fu/1e9:.1f} GB ({t_fu:.0f} us), ratio {un/fu:.0f}x")
```

Expected output:

```text
1 stages, 100,000,000 fp16 elements: unfused 0.4 GB (257 us), fused 0.4 GB (257 us), ratio 1x
3 stages, 100,000,000 fp16 elements: unfused 1.2 GB (772 us), fused 0.4 GB (257 us), ratio 3x
6 stages, 100,000,000 fp16 elements: unfused 2.4 GB (1543 us), fused 0.4 GB (257 us), ratio 6x
```

These are lower bounds from bandwidth alone and ignore launch overhead, which adds time of the order of microseconds per separate kernel and makes fusion look even better for small tensors. Fusion only helps chains of memory-bound operations; fusing a matmul with the elementwise operation that follows it (a bias and an activation, say) saves the extra write and read of the matmul output, which is the useful case in practice.

### Step 7: the same kernels as CUDA text

CUDA needs an NVIDIA GPU and `nvcc`, so these are for reading, not running. The vector add is the emulated kernel above:

```cuda
__global__ void vector_add(const float* x, const float* y, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // global thread index
    if (i < n) out[i] = x[i] + y[i];                 // guard for the overhang
}
// host side:
//   int block = 256, grid = (n + block - 1) / block;
//   vector_add<<<grid, block>>>(d_x, d_y, d_out, n);
```

The tiled matmul from Step 5. Each block computes one TILE×TILE tile of C, staging tiles of A and B in shared memory. The two `__syncthreads()` calls make sure all threads have finished loading before any computes, and finished computing before the tiles are overwritten:

```cuda
#define TILE 16
__global__ void matmul_tiled(const float* A, const float* B, float* C, int n) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.0f;
    for (int t = 0; t < (n + TILE - 1) / TILE; ++t) {
        int a_col = t * TILE + threadIdx.x;
        int b_row = t * TILE + threadIdx.y;
        As[threadIdx.y][threadIdx.x] = (row < n && a_col < n) ? A[row * n + a_col] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (b_row < n && col < n) ? B[b_row * n + col] : 0.0f;
        __syncthreads();
        for (int k = 0; k < TILE; ++k) acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        __syncthreads();
    }
    if (row < n && col < n) C[row * n + col] = acc;
}
// host side: dim3 block(TILE, TILE); dim3 grid((n + TILE - 1) / TILE, (n + TILE - 1) / TILE);
//            matmul_tiled<<<grid, block>>>(d_A, d_B, d_C, n);
```

Triton writes the same kind of kernel one level up: a program instance handles a whole block of elements as tensor operations, and the compiler decides how threads, warps and shared memory are used. This block is not run because Triton and a GPU are not available here:

```python
# no-run
import torch
import triton
import triton.language as tl


@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(axis=0)                    # which block of BLOCK elements
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n                             # the guard, as a vector mask
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)


def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    n = out.numel()
    grid = (triton.cdiv(n, 1024),)
    add_kernel[grid](x, y, out, n, BLOCK=1024)
    return out
```

### Step 8: the 16-bit formats

```python
import torch
from mixedprec import format_facts, max_relative_error, smallest_subnormal, stall_point, unit_roundoff

for name in ("fp32", "fp16", "bf16"):
    f = format_facts(name)
    print(f"{name}: max {f['max']:.4g}  smallest normal {f['smallest_normal']:.3g}  "
          f"smallest subnormal {smallest_subnormal(name):.3g}  u {f['unit_roundoff']:.3g}")

torch.manual_seed(0)
x = torch.rand(100_000) + 0.1
for name in ("fp16", "bf16"):
    print(f"{name}: worst relative rounding error over 1e5 values {max_relative_error(x, name):.3e} <= u = {unit_roundoff(name):.3e}")
```

Expected output:

```text
fp32: max 3.403e+38  smallest normal 1.18e-38  smallest subnormal 1.4e-45  u 5.96e-08
fp16: max 6.55e+04  smallest normal 6.1e-05  smallest subnormal 5.96e-08  u 0.000488
bf16: max 3.39e+38  smallest normal 1.18e-38  smallest subnormal 9.18e-41  u 0.00391
fp16: worst relative rounding error over 1e5 values 4.863e-04 <= u = 4.883e-04
bf16: worst relative rounding error over 1e5 values 3.889e-03 <= u = 3.906e-03
```

The measured worst error sits just under u, as the theory says. In bfloat16 an error of 0.4 percent per rounding is normal, which is why it is trained with fp32 accumulation and master weights.

### Step 9: accumulation stalls

Add 1.0 repeatedly in a 16-bit accumulator. The sum stops growing when the spacing between representable numbers reaches 2: 1 is then half a spacing, so the sum is a tie that rounds to the even neighbour, which is the old value.

```python
print("float16 running sum of ones stops at", stall_point("fp16"))
print("bfloat16 running sum of ones stops at", stall_point("bf16"))
```

Expected output:

```text
float16 running sum of ones stops at 2048
bfloat16 running sum of ones stops at 256
```

At 2048 float16 numbers are spaced 2 apart (2048 = 2¹¹, 11 bits of precision), so 2048 + 1 is a tie and rounds to even, back to 2048. bfloat16 reaches only 256 = 2⁸. Now a realistic case, the dot product of two length-4096 vectors with entries in [0, 1), accumulated in different formats:

```python
from mixedprec import sequential_sum

torch.manual_seed(0)
prods = (torch.rand(4096) * torch.rand(4096)).to(torch.float16)     # fp16 products
exact = float(prods.double().sum())
print(f"exact sum of the fp16 products: {exact:.3f}")
for acc in ("fp32", "fp16", "bf16"):
    s = sequential_sum(prods, acc)
    print(f"accumulate in {acc}: {s:9.3f}  relative error {abs(s - exact) / exact:.2e}")
```

Expected output:

```text
exact sum of the fp16 products: 1015.144
accumulate in fp32:  1015.144  relative error 4.49e-07
accumulate in fp16:   940.500  relative error 7.35e-02
accumulate in bf16:   256.000  relative error 7.48e-01
```

Same inputs, three accumulators, errors from about 4e-7 to 75 percent. This is why GPU matmul units multiply in 16 bits but accumulate in 32.

### Step 10: master weights, underflow and loss scaling

```python
w16 = torch.tensor(1.0, dtype=torch.float16)
w32 = torch.tensor(1.0)
update = 1e-4
print("fp16 weight after adding 1e-4:", float(w16 + torch.tensor(update, dtype=torch.float16)))
print("fp32 weight after adding 1e-4:", float(w32 + update))

grads = torch.tensor([2e-8, 1e-7, 3e-5])
S = 1024.0
print("fp16 gradients:         ", grads.half().tolist())
scaled = (grads * S).half()
print("scaled by 1024, then /S:", [round(v, 10) for v in (scaled.float() / S).tolist()])
```

Expected output:

```text
fp16 weight after adding 1e-4: 1.0
fp32 weight after adding 1e-4: 1.000100016593933
fp16 gradients:          [0.0, 1.1920928955078125e-07, 2.9981136322021484e-05]
scaled by 1024, then /S: [2e-08, 1e-07, 2.9996e-05]
```

The weight update of 1e-4 disappears in float16 and survives in float32, so the optimizer must update an fp32 copy. The first gradient, 2e-8, is below half the smallest float16 subnormal (6.0e-8 / 2 = 3.0e-8) and becomes 0; the second is rounded to a subnormal with a large relative error; with scaling by 1024 all three survive within float16 resolution (the first comes back as 2e-8, the third as 2.9996e-5). Scale too high and gradients overflow instead (above 65504 becomes inf), so the scale is adjusted dynamically:

```python
from mixedprec import DynamicLossScaler

scaler = DynamicLossScaler(init_scale=16.0, growth_interval=3)
events = [False, False, False, True, False, False, False]   # True = an inf or NaN gradient appeared
for step, found_inf in enumerate(events):
    applied = scaler.update(found_inf)
    print(f"step {step}: inf/nan={found_inf!s:<5}  update applied={applied!s:<5}  scale now {scaler.scale:g}")
```

Expected output:

```text
step 0: inf/nan=False  update applied=True   scale now 16
step 1: inf/nan=False  update applied=True   scale now 16
step 2: inf/nan=False  update applied=True   scale now 32
step 3: inf/nan=True   update applied=False  scale now 16
step 4: inf/nan=False  update applied=True   scale now 16
step 5: inf/nan=False  update applied=True   scale now 16
step 6: inf/nan=False  update applied=True   scale now 32
```

Three clean steps double the scale; the overflow at step 3 skips that update and halves the scale again. PyTorch's `GradScaler` uses the same rules, with growth 2, backoff 0.5 and by default a growth interval of 2000 steps.

## Use it

PyTorch implements all of this. `torch.autocast` runs matmul-like operations in 16 bits and keeps numerically sensitive ones in float32, and `torch.amp.GradScaler` is the dynamic loss scaler. Both also work on CPU with bfloat16, so we can check our scaler against the real one and train a small model both ways:

```python
def train(mode: str) -> float:
    torch.manual_seed(0)
    X = torch.randn(512, 20)
    y = X @ torch.randn(20, 1) + 0.1 * torch.randn(512, 1)
    model = torch.nn.Sequential(torch.nn.Linear(20, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    for _ in range(200):
        opt.zero_grad()
        if mode == "bf16":
            with torch.autocast("cpu", dtype=torch.bfloat16):
                out = model(X)                 # linear layers run in bfloat16
            loss = torch.nn.functional.mse_loss(out.float(), y)
        else:
            loss = torch.nn.functional.mse_loss(model(X), y)
        loss.backward()
        opt.step()                            # parameters and updates stay float32
    return float(loss.detach())

print("final loss fp32:", round(train("fp32"), 4))
print("final loss bf16 autocast:", round(train("bf16"), 4))

# Our scaler against torch.amp.GradScaler, step by step, with the same overflow events.
events = [False, False, False, True, False, False, False, False, False, False, True, True]
p = torch.nn.Parameter(torch.ones(2))
opt = torch.optim.SGD([p], lr=0.1)
ref = torch.amp.GradScaler("cpu", init_scale=16.0, growth_interval=3)
mine = DynamicLossScaler(16.0, growth_interval=3)
same = True
for inf in events:
    opt.zero_grad()
    ref.scale((p * p).sum()).backward()
    if inf:
        p.grad.fill_(float("inf"))
    ref.step(opt)
    ref.update()
    mine.update(inf)
    same &= ref.get_scale() == mine.scale
print("scale traces identical:", same)
```

Expected output:

```text
final loss fp32: 0.0237
final loss bf16 autocast: 0.0235
scale traces identical: True
```

The bfloat16 run reaches nearly the same loss as float32 even though every linear layer's inputs and outputs were rounded to 8 bits of precision, because the parameters and their updates stayed in float32, so the per-step rounding in the forward pass does not accumulate in the weights. On a GPU the same pattern is written with the CUDA device and `torch.float16` or `torch.bfloat16`; this block is not run:

```python
# no-run
import torch

model = model.cuda()
scaler = torch.amp.GradScaler("cuda")               # only needed for float16, not bfloat16
for X, y in loader:
    opt.zero_grad()
    with torch.autocast("cuda", dtype=torch.float16):
        loss = torch.nn.functional.mse_loss(model(X.cuda()), y.cuda())
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()

fused = torch.compile(lambda x, a, b: torch.nn.functional.gelu(a * x + b))   # fuses the chain into one kernel
```

To see real kernel behaviour, profile with `torch.profiler` and compare the time of each kernel with the roofline bound you computed; the gap is what is left to optimise.

## Common mistakes

- **Optimising arithmetic in a memory-bound kernel.** Computing the intensity first tells you whether faster math can help at all. For elementwise, normalisation and softmax kernels it cannot; fusion and smaller dtypes can.
- **Forgetting the bound ignores efficiency.** The roofline is a ceiling. Reaching 50 to 80 percent of it on a well-written kernel is good, and reaching the compute roof needs sizes large enough to fill the device.
- **Reading transposed or strided data from global memory.** Check which index varies fastest across threads in a warp; it should be the last (contiguous) one.
- **Skipping the bounds guard or the second `__syncthreads()`.** The first reads or writes past the array in the last block; the second lets a fast thread overwrite a shared tile that a slow thread is still using.
- **Using float16 without loss scaling, or bfloat16 with sloppy accumulation.** float16 needs scaling because of underflow; bfloat16 does not, but its 8 bits of precision make fp32 accumulation and master weights essential. Neither fixes a model that is unstable in float32.
- **Quoting hardware numbers as if they were fixed.** Peak FLOP/s depends on the precision and on whether tensor cores are used, and every product generation changes them. Take them from the current datasheet and say which.

## Summary

- A GPU runs a grid of blocks of threads; threads of a block are grouped in warps of 32 that execute together, share fast on-chip memory and synchronise with `__syncthreads()`.
- Arithmetic intensity I = FLOP / bytes decides the bound: time ≥ max(F/P, B/W), with ridge point P/W (about 200 FLOP/byte for the A100 figures used here). Elementwise ops and batch-1 decoding have I of order 1 and are memory-bound.
- Coalesced access, tiling (traffic divided by the tile size T) and kernel fusion (traffic divided by the number of fused stages) all work by moving fewer bytes.
- float16 (11 bits of precision, max 65504) needs loss scaling because small gradients underflow; bfloat16 (8 bits, float32 range) does not, but is coarser. Both need fp32 accumulation and fp32 master weights.
- A 16-bit running sum of ones stalls at 2048 (float16) and 256 (bfloat16); the same sum in float32 does not.
- Treat hardware numbers as datasheet values with a date, and treat the roofline as a bound, not a forecast.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Williams, S., Waterman, A., Patterson, D. (2009). Roofline: an insightful visual performance model for multicore architectures. *Communications of the ACM*, 52(4), 65-76. https://doi.org/10.1145/1498765.1498785
- Tillet, P., Kung, H. T., Cox, D. (2019). Triton: an intermediate language and compiler for tiled neural network computations. *MAPL 2019*. https://doi.org/10.1145/3315508.3329973
- Micikevicius, P., Narang, S., Alben, J., et al. (2018). Mixed precision training. *ICLR 2018*. https://arxiv.org/abs/1710.03740
- Kalamkar, D., Mudigere, D., Mellempudi, N., et al. (2019). A study of BFLOAT16 for deep learning training. https://arxiv.org/abs/1905.12322
- Dao, T., Fu, D. Y., Ermon, S., Rudra, A., Ré, C. (2022). FlashAttention: fast and memory-efficient exact attention with IO-awareness. *NeurIPS 2022*. https://arxiv.org/abs/2205.14135
- Higham, N. J. (2002). *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM. Chapters 2 and 4.
- NVIDIA. CUDA C++ Programming Guide (programming model and memory hierarchy chapters). https://docs.nvidia.com/cuda/cuda-c-programming-guide/
- NVIDIA. A100 Tensor Core GPU datasheet (peak throughput and memory bandwidth figures used above); H200 Tensor Core GPU datasheet (141 GB, 4.8 TB/s); DGX B200 / Blackwell datasheet (about 8 TB/s per GPU). Figures as of 2025.
- Huyen, C. (2025). *AI Engineering*, O'Reilly (inference bottlenecks: compute-bound versus memory-bandwidth-bound).
