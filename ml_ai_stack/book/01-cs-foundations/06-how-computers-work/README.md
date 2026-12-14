# 1.6 How computers work: CPU, memory, GPU, parallelism

> Track: **Core** · Time: ~75 min · Prerequisites: [1.1 Complexity and Big-O](../01-complexity-and-big-o/README.md), [0.6 NumPy essentials](../../00-start-here/06-numpy-essentials/README.md)
>
> You will be able to: explain why the same O(n) loop can run 100 times faster in NumPy than in Python, reason about memory access patterns and the memory hierarchy, say when a GPU helps, and choose between threads and processes for parallel Python code.

**Origin.** Almost every computer today follows the stored-program design described in John von Neumann's *First Draft of a Report on the EDVAC* (1945), which summarised the design work of the ENIAC/EDVAC team at the Moore School: one memory holds both instructions and data, and a processor fetches and executes instructions one after another ([von Neumann 1945](#references)). The limit on parallel speedup was stated by Gene Amdahl in 1967 ([Amdahl 1967](#references)).

## Why this matters

Big-O counts steps, but steps are not equally expensive. Reading a number that is already in the CPU's cache is about a hundred times faster than fetching it from main memory, and fetching it from a disk is thousands of times slower again. This is why NumPy beats a Python loop, why "a model that fits in GPU memory" is a hard constraint for LLMs, why data loaders use several processes, and why `torch.matmul` on a GPU can be a hundred times faster than on a CPU while copying a small tensor to the GPU and back can make a program slower. You do not need to design hardware, but you need a mental model of it to predict where time goes.

## Intuition

Picture a cook (the CPU core) in a kitchen. Ingredients on the cutting board are at hand instantly (registers). The fridge next to the cook takes a second or two (cache). The basement storeroom takes a minute (main memory, RAM). The supermarket across town takes an hour (disk or network). A good cook fetches a whole crate at once and uses everything in it before going back. Computers do the same: memory moves in blocks, and code that uses neighbouring data together runs fast.

Now the work itself. A Python loop is a cook who reads the recipe aloud before every single cut: "take the next item, check what type it is, look up how to add that type, add, store the result". NumPy hands the cook one instruction, "add these two million numbers", and the cook does it with both hands, several items per motion (SIMD). A GPU is a kitchen with thousands of junior cooks who each do simple cuts in lockstep: unbeatable for chopping a mountain of onions (matrix multiplication), poor for one intricate dish with many dependent steps.

## The idea, precisely

### Bits, bytes and integers

A **bit** is 0 or 1; a **byte** is 8 bits. Memory is a long array of bytes, each with an integer **address**. A 64-bit CPU works natively on 64-bit (8-byte) **words**. Storage units: 1 KB = 1,000 bytes, 1 KiB = 1,024 bytes; operating systems and vendors mix the two, so a "16 GB" RAM stick is 16 GiB.

A fixed-width signed integer uses **two's complement**: with b bits it holds −2^(b−1) to 2^(b−1) − 1, and the bit pattern of a negative n is the pattern of n + 2^b. An 8-bit integer holds −128 to 127, and 127 + 1 wraps to −128. Python's own `int` grows as needed and never overflows, but NumPy's `int8`, `int32`, `int64` are fixed width and wrap. Real numbers use floating point, the subject of [1.7 Floating point](../07-floating-point/README.md).

### The CPU

A **core** fetches an instruction, decodes it, executes it, and moves to the next, billions of times per second (a 3 GHz clock ticks 3 × 10⁹ times a second, about 0.33 ns per cycle). Modern cores execute several instructions per cycle when they are independent, and guess ahead at branches (branch prediction). A CPU has several cores (typically 4 to 16 in a laptop, up to a few hundred in a server), each able to run its own stream of instructions.

**SIMD** (single instruction, multiple data) instructions apply one operation to a short vector of values held in a wide register. With 256-bit AVX2 registers one instruction adds 4 float64 or 8 float32 numbers; AVX-512 doubles that; ARM CPUs have NEON and SVE. Compiled libraries such as NumPy and BLAS use SIMD in their inner loops. Plain Python cannot.

### The memory hierarchy

| Level | Typical size | Approximate latency |
| --- | --- | --- |
| registers | a few hundred bytes per core | under 1 ns (a cycle) |
| L1 cache | tens of KB per core | about 1 ns |
| L2 cache | hundreds of KB to a few MB per core | a few ns |
| L3 cache | several MB to hundreds of MB, shared | about 10 to 40 ns |
| main memory (DRAM) | GB to TB | about 50 to 100 ns |
| NVMe SSD | TB | about 10 to 100 µs |
| spinning hard disk | TB | about 5 to 10 ms |
| network round trip within a data center | | about 0.1 to 0.5 ms |
| network round trip across an ocean | | about 100 ms |

These are **orders of magnitude**, not specifications; they vary by a factor of 2 or more across machines and generations ([Hennessy and Patterson 2017](#references); see also the "latency numbers every programmer should know" table popularized by Jeff Dean and Peter Norvig). The ratios are what matter: L1 to DRAM is about 100×, DRAM to SSD about 1,000×, SSD to a disk seek about 100×.

Two properties make caches work:

- **Spatial locality.** Memory moves between levels in **cache lines**, 64 bytes on most x86 and many ARM CPUs (some, such as Apple's M-series, use 128). Reading one float64 brings its 7 neighbours along for free. Walking an array in memory order uses every byte fetched; jumping around wastes most of each line.
- **Temporal locality.** Recently used data is likely still cached. Algorithms that reuse a block of data many times before moving on (blocked matrix multiplication, for example) run near the CPU's peak.

A NumPy 2-D array is stored **row-major** by default ("C order"): `a[i, j]` and `a[i, j+1]` are neighbours in memory; `a[i, j]` and `a[i+1, j]` are a whole row apart.

**Bandwidth** (bytes per second) matters as much as latency for big arrays. A desktop's DRAM delivers tens of GB/s; the HBM memory on a data-center GPU delivers a few TB/s (an NVIDIA H100 SXM lists about 3.35 TB/s). Many ML operations, such as adding two tensors or applying an activation function, do one or two arithmetic operations per number loaded and are **memory-bound**: their speed is set by bandwidth, not by arithmetic.

### CPU versus GPU

A CPU has a few powerful cores optimized for **latency**: finish one complicated, branchy instruction stream as fast as possible, with big caches and clever prediction. A GPU has thousands of simple arithmetic lanes (an H100 SXM has 16,896 FP32 lanes) optimized for **throughput**: run the same small program on huge numbers of data elements at once, hiding memory latency by switching between thousands of threads. Recent GPUs add **tensor cores**, units that multiply small matrices in low precision (float16, bfloat16, 8-bit formats) at many times the plain floating-point rate.

A GPU wins when the work is large, regular and data-parallel: matrix multiplications, convolutions, elementwise operations on big tensors. It loses when the work is small, sequential or branchy, or when data must cross the PCIe bus between CPU memory and GPU memory (tens of GB/s, far below the GPU's internal bandwidth). Rule of thumb: move data to the GPU once, do a lot of work there, bring back only results.

### Parallelism: processes, threads and the GIL

- A **process** is a running program with its own private memory. Processes share nothing unless you arrange it, so communicating means copying data (pickling it, in Python).
- A **thread** is a stream of execution inside a process. Threads share the process's memory, so they communicate cheaply, and can corrupt each other's data without locks.
- **Concurrency** is having several tasks in progress at once (they may take turns); **parallelism** is actually running them at the same instant on different cores.

Standard CPython has a **global interpreter lock (GIL)**: only one thread at a time executes Python bytecode. So:

| Workload | Threads | Processes |
| --- | --- | --- |
| I/O-bound (network, disk, sleeping) | good: a thread waiting on I/O releases the GIL | work, with more overhead |
| CPU-bound pure Python | no speedup, often slightly slower | real speedup, minus the cost of starting processes and copying data |
| CPU-bound NumPy, PyTorch, compiled code | often good: many such calls release the GIL while they run | work; often unnecessary because the library is already multithreaded |

**Free-threaded Python.** PEP 703 proposed making the GIL optional. Python 3.13 (October 2024) shipped an *experimental* free-threaded build, a separate interpreter usually installed as `python3.13t`; Python 3.14 (October 2025) made that build officially supported under PEP 779, but it is still a separate, optional build. As of Python 3.14 the default CPython build has the GIL, and some C-extension packages do not yet support the free-threaded build. `sys._is_gil_enabled()` (3.13 and later) tells you which you are running. Check the "What's New" notes of your Python version before relying on either behaviour.

**Amdahl's law.** If a fraction p of a program's work can be parallelized perfectly over N workers and the rest is serial, the speedup is

```text
S(N) = 1 / ((1 − p) + p / N)        and     S(N) → 1 / (1 − p)   as N → ∞
```

With p = 0.9, even infinitely many cores give at most a 10× speedup, because the serial 10% remains. Profile and shrink the serial part before buying more cores.

## Build it

The helper functions are in [`src/hardware_demo.py`](src/hardware_demo.py). Timings in this section depend on your machine; the code prints them, and the text describes typical ratios.

### Step 1: integers are bit patterns

```python
import sys
import numpy as np
from hardware_demo import to_binary, from_binary, wrap_int

for n in [5, -5, 127, -128]:
    print(f"{n:>5} -> {to_binary(n, 8)}")
print("01111111 + 1 as int8:", wrap_int(127 + 1, 8), " NumPy agrees:", (np.array([127], dtype=np.int8) + 1)[0])
print("Python int never wraps:", 2**64 + 1, " int64 range ends at", np.iinfo(np.int64).max)
print("round trip:", from_binary(to_binary(-37, 16)))
```

Expected output:

```text
    5 -> 00000101
   -5 -> 11111011
  127 -> 01111111
 -128 -> 10000000
01111111 + 1 as int8: -128  NumPy agrees: -128
Python int never wraps: 18446744073709551617  int64 range ends at 9223372036854775807
round trip: -37
```

NumPy wrapped silently, with no warning. Counting tokens in an `int16` array, or summing pixel values in `uint8`, is a classic source of silent garbage.

### Step 2: how much memory a number takes

A Python `float` is a full object (a header plus the 8-byte value), and a list stores an 8-byte pointer to each object. A NumPy array stores the raw 8-byte values side by side.

```python
n = 1_000_000
as_list = [float(i) for i in range(n)]
as_array = np.arange(n, dtype=np.float64)
list_bytes = sys.getsizeof(as_list) + sum(sys.getsizeof(x) for x in as_list)
print(f"one Python float: {sys.getsizeof(1.0)} bytes")
print(f"list of 1M floats: about {list_bytes / 1e6:.0f} MB;  float64 array: {as_array.nbytes / 1e6:.0f} MB;"
      f"  float32 array: {as_array.astype(np.float32).nbytes / 1e6:.0f} MB")
```

Expected output (64-bit CPython 3.13):

```text
one Python float: 24 bytes
list of 1M floats: about 32 MB;  float64 array: 8 MB;  float32 array: 4 MB
```

Four times the memory means four times the bytes to drag through the memory hierarchy. Halving the precision halves it again, which is one reason ML uses 32- and 16-bit floats.

### Step 3: a Python loop versus vectorized NumPy

```python
import time
from hardware_demo import python_sum, python_dot

rng = np.random.default_rng(0)
x = rng.random(2_000_000)
y = rng.random(2_000_000)
xl, yl = x.tolist(), y.tolist()


def best_time(f, repeats=3):
    """Fastest of a few runs, to reduce noise from other programs."""
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        f()
        best = min(best, time.perf_counter() - t0)
    return best


t_py, t_np = best_time(lambda: python_sum(xl)), best_time(lambda: x.sum())
print(f"sum : Python loop {t_py * 1e3:7.1f} ms   NumPy {t_np * 1e3:6.2f} ms   ratio {t_py / t_np:5.0f}x")
t_py, t_np = best_time(lambda: python_dot(xl, yl)), best_time(lambda: x @ y)
print(f"dot : Python loop {t_py * 1e3:7.1f} ms   NumPy {t_np * 1e3:6.2f} ms   ratio {t_py / t_np:5.0f}x")
assert np.isclose(python_dot(xl, yl), x @ y)
```

The ratios depend on the machine and the NumPy build, typically from about 5× to a few hundred×; the printed numbers will vary. The answers agree (up to rounding: the two add the numbers in different orders, see chapter 1.7). Same O(n) algorithm, very different constant: the Python loop pays interpreter overhead and pointer chasing for every element, while NumPy runs one compiled loop over contiguous memory, using SIMD instructions where the CPU has them.

### Step 4: memory order matters

Summing a 4,000 × 4,000 row-major array one row at a time reads memory sequentially. Summing it one column at a time jumps 32,000 bytes between consecutive elements: the CPU cannot use SIMD on neighbouring values or prefetch ahead as well, and each cache line is fetched to deliver one value now and the other seven only later, if the line survives in cache. On arrays larger than the cache, most of each line is wasted.

```python
a = rng.random((4_000, 4_000))          # 128 MB, row-major (C order)
print("row stride:", a.strides[0], "bytes   element stride:", a.strides[1], "bytes")


def sum_by_rows():
    return sum(a[i, :].sum() for i in range(a.shape[0]))


def sum_by_cols():
    return sum(a[:, j].sum() for j in range(a.shape[1]))


t_rows, t_cols = best_time(sum_by_rows), best_time(sum_by_cols)
print(f"row by row: {t_rows * 1e3:.0f} ms   column by column: {t_cols * 1e3:.0f} ms   ratio {t_cols / t_rows:.1f}x")
assert np.isclose(sum_by_rows(), sum_by_cols())
```

Expected output for the first line (the timings vary; column-by-column is typically 2 to 10 times slower):

```text
row stride: 32000 bytes   element stride: 8 bytes
```

Same number of additions, same answer, different speed, purely because of the access pattern. In pandas, a column is contiguous, which is why column operations are fast and row-by-row `iterrows` loops are slow.

### Step 5: threads, processes and the GIL

First an I/O-bound job: eight "downloads" of 0.1 s each. Waiting releases the GIL, so threads overlap the waits.

```python
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from hardware_demo import fake_download, count_primes

t0 = time.perf_counter()
for _ in range(8):
    fake_download(0.1)
t_serial = time.perf_counter() - t0

t0 = time.perf_counter()
with ThreadPoolExecutor(max_workers=8) as pool:
    list(pool.map(fake_download, [0.1] * 8))
t_threads = time.perf_counter() - t0
print(f"I/O-bound: serial {t_serial:.2f} s, 8 threads {t_threads:.2f} s")
```

This prints about 0.8 s for the serial version and about 0.1 s for the threads.

Now a CPU-bound job in pure Python: counting primes by trial division, split into 4 chunks.

```python
chunks = [(i * 75_000, (i + 1) * 75_000) for i in range(4)]

t0 = time.perf_counter()
serial = sum(map(count_primes, chunks))
t_serial = time.perf_counter() - t0

t0 = time.perf_counter()
with ThreadPoolExecutor(max_workers=4) as pool:
    threaded = sum(pool.map(count_primes, chunks))
t_threads = time.perf_counter() - t0

t0 = time.perf_counter()
with ProcessPoolExecutor(max_workers=4) as pool:
    multiproc = sum(pool.map(count_primes, chunks))
t_procs = time.perf_counter() - t0

assert serial == threaded == multiproc
print(f"primes below 300,000: {serial}")
print(f"CPU-bound: serial {t_serial:.2f} s, 4 threads {t_threads:.2f} s, 4 processes {t_procs:.2f} s")
print("GIL enabled in this interpreter:", sys._is_gil_enabled())
```

Expected output for the first line (the timings vary):

```text
primes below 300,000: 25997
```

With the standard GIL build, the threads take about as long as the serial loop, and the processes are faster by a factor somewhat below the number of cores you have (process start-up and pickling cost something, and the last chunk has the biggest numbers, so it takes longest). On a free-threaded build the threads would speed up too, and the last line would print False.

### Step 6: Amdahl's law

```python
from hardware_demo import amdahl_speedup

for p in [0.5, 0.9, 0.99]:
    row = "  ".join(f"N={n:>4}: {amdahl_speedup(p, n):5.2f}x" for n in [2, 8, 64, 1024])
    print(f"p={p:<4}  {row}")
```

Expected output:

```text
p=0.5   N=   2:  1.33x  N=   8:  1.78x  N=  64:  1.97x  N=1024:  2.00x
p=0.9   N=   2:  1.82x  N=   8:  4.71x  N=  64:  8.77x  N=1024:  9.91x
p=0.99  N=   2:  1.98x  N=   8:  7.48x  N=  64: 39.26x  N=1024: 91.18x
```

A 1,024-core machine speeds up a 90%-parallel program less than 10×.

## Use it

What this means for the tools you will use:

- **NumPy, pandas, scikit-learn**: write whole-array operations, not Python loops. Many NumPy operations (matrix multiply through BLAS, and some others) already use several cores. Check `np.show_config()` to see which BLAS you have.
- **PyTorch on CPU**: operations are vectorized and multithreaded; `torch.get_num_threads()` reports how many threads it uses.
- **PyTorch on GPU**: `x = x.to("cuda")` copies data across PCIe once. Then keep work on the device; calling `.item()` or `.cpu()` inside a training loop forces the CPU to wait for the GPU.
- **Data loading**: `torch.utils.data.DataLoader(num_workers=k)` uses *processes*, because decoding images or tokenizing text in Python is CPU-bound and the GIL would serialize threads.
- **Many API calls or downloads**: threads (`ThreadPoolExecutor`) or `asyncio`, because the work is waiting.
- **CPU-bound pure Python**: `ProcessPoolExecutor` or `multiprocessing`, or better, rewrite the hot loop with NumPy.

A quick look at how much faster compiled matrix multiplication is than the arithmetic count suggests:

```python
import torch

n = 512
A = rng.random((n, n))
B = rng.random((n, n))
t = best_time(lambda: A @ B)
print(f"NumPy {n}x{n} matmul: {2 * n**3 / t / 1e9:.1f} GFLOP/s")
At, Bt = torch.from_numpy(A), torch.from_numpy(B)
assert torch.allclose(At @ Bt, torch.from_numpy(A @ B))
print("torch CPU threads:", torch.get_num_threads(), " GPU available:", torch.cuda.is_available())
```

A matrix multiply of two n × n matrices needs about 2n³ floating-point operations (n³ multiplies and n³ adds). Expect tens of GFLOP/s on a laptop CPU in float64 and hundreds of GFLOP/s to a few TFLOP/s on a large multi-core server; a Python triple loop manages roughly 0.01 to 0.1 GFLOP/s. A data-center GPU reaches hundreds of TFLOP/s in low precision on tensor cores. The thread count and GPU line depend on your machine.

## Common mistakes

- **Looping in Python over NumPy arrays.** `for i in range(len(x)): y[i] = 2 * x[i]` throws away the speed of NumPy. Write `y = 2 * x`.
- **Walking arrays against their memory order.** Iterating over columns of a C-order array, or rows of a column-oriented table, can be several times slower. Transpose or copy once (`np.ascontiguousarray`) if you must.
- **Using threads to speed up CPU-bound Python.** With the GIL they take turns. Use processes, vectorize, or use a library that releases the GIL.
- **Tiny tasks in a process pool.** Each task is pickled, sent to a child process and sent back; if the task takes microseconds, the overhead dominates. Give each worker big chunks.
- **Timing GPU code without synchronizing, or including the first call.** GPU operations run asynchronously, and the first call pays for start-up and memory allocation. Warm up, then call `torch.cuda.synchronize()` before reading the clock.

## Summary

- Memory is a hierarchy: registers, L1/L2/L3 caches, DRAM, SSD, disk, network, each slower than the one above, from a few times (between cache levels) to about 1,000 times (DRAM to SSD) (approximate orders of magnitude). Data moves in 64-byte (sometimes 128-byte) cache lines.
- Contiguous, sequential access is fast; strided or random access wastes cache lines. NumPy arrays are row-major by default.
- NumPy beats Python loops by avoiding per-element interpreter overhead and boxed objects and by using SIMD; same Big-O, far smaller constant.
- GPUs trade latency for throughput: thousands of lanes and TB/s memory bandwidth for large, regular work such as matrix multiplication; moving data over PCIe is comparatively slow.
- Standard CPython's GIL lets one thread run Python bytecode at a time: threads for I/O-bound work, processes for CPU-bound pure Python. Free-threaded builds exist since 3.13 (experimental) and are officially supported but optional in 3.14. Amdahl's law caps the speedup at 1/(1 − p).

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- von Neumann, J. (1945). *First Draft of a Report on the EDVAC*. Moore School of Electrical Engineering, University of Pennsylvania. Reprinted in *IEEE Annals of the History of Computing*, 15(4), 27–75 (1993). https://doi.org/10.1109/85.238389
- Amdahl, G. M. (1967). Validity of the single processor approach to achieving large scale computing capabilities. *AFIPS Spring Joint Computer Conference*, 483–485. https://doi.org/10.1145/1465482.1465560
- Hennessy, J. L., Patterson, D. A. (2017). *Computer Architecture: A Quantitative Approach*, 6th ed. Morgan Kaufmann. Chapter 2 (memory hierarchy) and Chapter 4 (data-level parallelism: SIMD and GPUs).
- Norvig, P. Teach Yourself Programming in Ten Years (includes a table of approximate latencies). https://norvig.com/21-days.html
- Drepper, U. (2007). What Every Programmer Should Know About Memory. https://people.freebsd.org/~lstewart/articles/cpumemory.pdf
- Gross, S. (2023). PEP 703: Making the Global Interpreter Lock Optional in CPython. https://peps.python.org/pep-0703/
- Python Software Foundation. What's New in Python 3.13 and 3.14 (free-threaded CPython). https://docs.python.org/3/whatsnew/3.14.html ; PEP 779. https://peps.python.org/pep-0779/
- NVIDIA (2022). *NVIDIA H100 Tensor Core GPU Architecture* (whitepaper).
