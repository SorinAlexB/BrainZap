# 14.5 Distributed training

> Track: **Deep** · Time: ~110 min · Prerequisites: [8.8 Optimizers](../../08-deep-learning-core/08-optimizers/README.md), [14.4 GPU programming basics](../04-gpu-programming-basics/README.md), [14.1 Reproducibility](../01-reproducibility/README.md)
>
> You will be able to: show that data-parallel training with gradient averaging equals large-batch SGD (and when it does not), compute the traffic and time of an all-reduce, work out the per-GPU memory of ZeRO and FSDP, explain how pipeline and tensor parallelism split a model that no longer fits on one device, see how stale gradients limit asynchronous SGD, tune the learning rate with the batch size, and measure and fix a starved accelerator.

**Origin.** Synchronous data parallelism with gradient averaging became the default for large vision models after [Goyal et al. (2017)](#references) trained ImageNet with batches of 8192 images using a linear learning-rate scaling rule. Efficient all-reduce algorithms come from the message-passing literature ([Thakur et al. 2005](#references); [Patarasuk and Yuan 2009](#references)). Models too big for one GPU led to pipeline parallelism ([Huang et al. 2019](#references), GPipe), tensor parallelism inside each layer ([Shoeybi et al. 2019](#references), Megatron-LM) and sharding of the training state ([Rajbhandari et al. 2020](#references), ZeRO; PyTorch's FSDP implements the same idea, [Zhao et al. 2023](#references)).

## Why this matters

A 7-billion-parameter model trained with Adam in mixed precision needs about 112 GB just for weights, gradients and optimizer state, before a single activation is stored. No single GPU has that. Even when a model fits, training on one GPU may take months. Distributed training is the set of techniques that split the data, the model or the training state over many devices, and each technique has a cost you can compute: bytes on the wire, bubbles in a pipeline, memory per device. Knowing the arithmetic lets you read a training log or a cluster bill and see whether the system is limited by compute, communication or memory.

## Intuition

Four ways to use more than one GPU, from simplest to most involved:

| Technique | What is split | What is communicated | Fixes |
| --- | --- | --- | --- |
| Data parallel | the batch; every GPU holds the full model | gradients, once per step (all-reduce) | too slow |
| ZeRO / FSDP | the training state: optimizer state, gradients, weights | gradients and, in stage 3, weights (reduce-scatter, all-gather) | state too big |
| Pipeline parallel | the layers, as consecutive stages | activations between stages | model too big, slow links |
| Tensor parallel | the matrices inside a layer | activations, twice per layer per direction | layer too big, fast links needed |

Large runs combine them, which is called 3D parallelism: a total of d · t · p GPUs for d data-parallel replicas, tensor-parallel groups of size t and p pipeline stages.

```mermaid
flowchart LR
    subgraph DP[Data parallel: same model, different data]
      A1[GPU 0: layers 1-4, batch shard 0] --- AR((all-reduce gradients))
      A2[GPU 1: layers 1-4, batch shard 1] --- AR
    end
    subgraph PP[Pipeline: different layers, same data flows through]
      B1[GPU 0: layers 1-2] --> B2[GPU 1: layers 3-4]
    end
    subgraph TP[Tensor parallel: one layer split across GPUs]
      C1[GPU 0: left half of W] --- S((sum partial outputs))
      C2[GPU 1: right half of W] --- S
    end
```

## The idea, precisely

### Data parallelism equals a large batch

Let the loss over a batch of B examples be the mean, L(w) = (1/B) Σᵢ ℓᵢ(w). Split the batch into K shards S₁ … S_K of sizes B₁ … B_K with ΣBₖ = B. The gradient of the mean loss over shard k is gₖ = (1/Bₖ) Σ_{i∈Sₖ} ∇ℓᵢ. Then

```text
∇L = (1/B) Σᵢ ∇ℓᵢ = (1/B) Σₖ Bₖ gₖ = Σₖ (Bₖ / B) gₖ
```

so the full-batch gradient is the size-weighted average of the shard gradients. With equal shards, Bₖ = B/K, it is the plain average (1/K) Σₖ gₖ, which is exactly what an all-reduce followed by division by K computes. Every worker applies the same update to the same weights, so the replicas never drift apart, and the whole procedure is large-batch SGD with batch size B. Gradient accumulation (summing K micro-batch gradients on one GPU before stepping, each from a loss divided by K so that the sum equals the batch-B mean) is the same computation in sequence rather than in parallel.

Two caveats follow from the derivation. First, the equality needs a loss that is a mean (or sum) over independent examples; layers whose output for one example depends on the other examples in its batch break it. BatchNorm in training mode computes statistics over the local shard, so K workers with batch B/K see different statistics from one worker with batch B. Second, a bigger batch changes the optimization: with batch size multiplied by K, a common heuristic is to multiply the learning rate by K, with a warm-up period ([Goyal et al. 2017](#references)). That is a rule of thumb which holds up to a point, not a theorem.

### All-reduce and its cost

An **all-reduce** gives every worker the elementwise sum (or average) of all workers' vectors. A naive version sends every vector to one root, sums, and broadcasts: the root's link carries 2(P−1)N bytes for P workers and N bytes of gradient, so the time grows with P. The **ring all-reduce** splits each vector into P chunks and has two phases of P−1 steps each:

```text
reduce-scatter: in each step every worker sends one chunk to its right neighbour,
                which adds it to its own copy; afterwards worker p holds the fully
                summed chunk (p+1) mod P.
all-gather:     in each step every worker forwards one finished chunk to its right
                neighbour; afterwards everyone has every summed chunk.
```

Each step moves N/P bytes per worker, so each worker sends

```text
2 (P − 1) / P · N   bytes,     which tends to 2N as P grows
```

and the time, with link bandwidth W (bytes/s) and per-message latency α (s), is

```text
T_ring = 2 (P − 1) · α  +  2 (P − 1) / P · N / W
```

This volume is optimal for a bandwidth-only cost model ([Patarasuk and Yuan 2009](#references)). The latency term grows with P, which is why at large scale systems use tree or hierarchical variants.

### ZeRO and FSDP: shard the training state

With mixed-precision Adam, Ψ parameters need per parameter: 2 bytes for the half-precision weights, 2 bytes for the half-precision gradients, and K = 12 bytes of optimizer state (a float32 master copy of the weights, the momentum m and the variance v, 4 bytes each). That is (2 + 2 + K)Ψ = 16Ψ bytes on every data-parallel replica. ZeRO ([Rajbhandari et al. 2020](#references)) observes that replicas hold identical copies and partitions them across the Nd data-parallel ranks in three stages:

```text
stage 0 (plain data parallel):          (2 + 2 + K) Ψ
stage 1, shard optimizer state:          2Ψ + 2Ψ + K Ψ / Nd
stage 2, also shard gradients:           2Ψ + (2 + K) Ψ / Nd
stage 3, also shard weights (= FSDP):    (2 + 2 + K) Ψ / Nd
```

Stages 1 and 2 keep the communication of plain data parallelism (a reduce-scatter plus an all-gather of the same total volume as an all-reduce). Stage 3 must gather the weights of each layer just before it is used in the forward pass and again in the backward pass, which raises the volume to about 1.5 times that of plain data parallelism. You trade bandwidth for memory. These formulas count model state only; activations, temporary buffers and memory fragmentation come on top.

### Pipeline parallelism and the bubble

Split the layers into p consecutive stages on p devices and split each batch into m micro-batches that flow through the stages. Stage s can start micro-batch i only after stage s−1 has finished it, so at the start and end of a step some stages sit idle: the **bubble**. If every stage takes the same time per micro-batch,

```text
bubble fraction = (p − 1) / (m + p − 1)
```

For forward and backward passes of equal cost the step takes 2(m + p − 1) time units while each stage works 2m of them. (In practice backward costs about twice forward; the bubble fraction is unchanged as long as all stages are equally fast.) A schedule that runs all forwards and then all backwards (GPipe) stores the activations of all m micro-batches at the first stage. The "one forward, one backward" schedule (1F1B, from [PipeDream, Narayanan et al. 2019](#references)) starts backward passes early and keeps at most p micro-batches in flight at the first stage, with the same bubble. More micro-batches shrink the bubble but each one is smaller and may use the hardware less efficiently.

### Tensor parallelism

A transformer MLP block computes Y = GELU(X·A)·B with A of shape d×h and B of shape h×d. Split A by columns, A = [A₁ A₂ … A_t], and B by rows, B = [B₁; B₂; …; B_t]. GELU acts on each element, so it acts on each column block independently:

```text
Y = GELU(X A) B = Σᵣ GELU(X Aᵣ) Bᵣ
```

Rank r computes GELU(X·Aᵣ)·Bᵣ without talking to anyone, and one all-reduce (sum) of the t partial outputs gives Y ([Shoeybi et al. 2019](#references)). Splitting A by rows instead would require summing the partial pre-activations before applying GELU, because GELU(a + b) ≠ GELU(a) + GELU(b): an extra communication in the middle. Self-attention is split the same way, giving each rank a subset of the heads. A transformer layer then needs two all-reduces in the forward pass and two in the backward pass, of activation size, which is why tensor parallelism is used inside a node, where links are fastest.

## Build it

The code is in [`src/allreduce_sim.py`](src/allreduce_sim.py), [`src/sharding_mem.py`](src/sharding_mem.py), [`src/parallel_sched.py`](src/parallel_sched.py) and [`src/gloo_demo.py`](src/gloo_demo.py). "Workers" are list entries in one process: we count the traffic that would flow and check the arithmetic against single-worker computations.

### Step 1: data-parallel gradients equal the large-batch gradient

```python
import numpy as np
import torch

from allreduce_sim import data_parallel_grad, flat_grad, sgd_apply

def make_model(batchnorm=False):
    torch.manual_seed(0)
    layers = [torch.nn.Linear(10, 16)] + ([torch.nn.BatchNorm1d(16)] if batchnorm else []) \
             + [torch.nn.Tanh(), torch.nn.Linear(16, 1)]
    return torch.nn.Sequential(*layers)

g = torch.Generator().manual_seed(1)
X, y = torch.randn(64, 10, generator=g), torch.randn(64, 1, generator=g)

model = make_model()
full = flat_grad(model, X, y)
print(f"{'workers':>8} {'max |dp grad - full-batch grad|':>34}")
for k in (1, 2, 4, 8):
    err = (data_parallel_grad(model, X, y, k) - full).abs().max().item()
    print(f"{k:>8} {err:>34.2e}")
```

Expected output:

```text
 workers    max |dp grad - full-batch grad|
       1                           0.00e+00
       2                           1.19e-07
       4                           3.73e-08
       8                           5.96e-08
```

The differences are at the level of float32 rounding (about 1e-7 here): the sums are added in a different order, which is the effect from [14.1](../01-reproducibility/README.md). Now whole training runs. Run 30 SGD steps with one worker on the batch of 64, and with 4 workers of 16:

```python
a, b = make_model(), make_model()
for _ in range(30):
    sgd_apply(a, flat_grad(a, X, y), lr=0.1)
    sgd_apply(b, data_parallel_grad(b, X, y, 4), lr=0.1)
wa = torch.cat([p.detach().reshape(-1) for p in a.parameters()])
wb = torch.cat([p.detach().reshape(-1) for p in b.parameters()])
print("largest weight difference after 30 steps:", f"{(wa - wb).abs().max().item():.1e}")
print("loss, 1 worker :", round(torch.nn.functional.mse_loss(a(X), y).item(), 6))
print("loss, 4 workers:", round(torch.nn.functional.mse_loss(b(X), y).item(), 6))
```

Expected output:

```text
largest weight difference after 30 steps: 8.9e-08
loss, 1 worker : 0.790467
loss, 4 workers: 0.790467
```

### Step 2: two ways the equivalence breaks

Unequal shards need a weighted average. With 61 examples on 4 workers (shards of 16, 15, 15, 15) the plain average of the four gradients is wrong, the weighted one is right. And BatchNorm, whose statistics depend on the shard, makes data parallelism a different algorithm from the large batch.

```python
X61, y61 = X[:61], y[:61]
ref = flat_grad(model, X61, y61)
for weighted in (True, False):
    err = (data_parallel_grad(model, X61, y61, 4, weighted=weighted) - ref).abs().max().item()
    print(f"61 examples on 4 workers, weighted={weighted!s:<5}: max error {err:.1e}")

bn = make_model(batchnorm=True)
gb = flat_grad(bn, X, y)
gd = data_parallel_grad(bn, X, y, 4)
print(f"BatchNorm model, relative gradient difference: {((gd - gb).norm() / gb.norm()).item():.2f}")
```

Expected output:

```text
61 examples on 4 workers, weighted=True : max error 1.2e-07
61 examples on 4 workers, weighted=False: max error 1.2e-02
BatchNorm model, relative gradient difference: 0.15
```

The 15 percent gap is not a bug in the averaging; each shard of 16 normalises with its own mean and variance. Practical remedies are synchronised BatchNorm (statistics all-reduced across workers) or normalisation layers such as LayerNorm that act on a single example.

### Step 3: a ring all-reduce

```python
from allreduce_sim import allreduce_time, naive_allreduce_time, ring_allreduce

print(f"{'P':>3} {'steps':>6} {'sent per worker':>16} {'2(P-1)/P * N':>14}  sums correct")
for P in (2, 4, 8):
    vecs = [np.random.default_rng(i).normal(size=1024) for i in range(P)]
    out, st = ring_allreduce(vecs)
    ok = all(np.allclose(o, np.sum(vecs, axis=0)) for o in out)
    print(f"{P:>3} {st['steps']:>6} {st['max_sent_per_worker']:>16} {st['formula']:>14.0f}  {ok}")
```

Expected output:

```text
  P  steps  sent per worker   2(P-1)/P * N  sums correct
  2      2             1024           1024  True
  4      6             1536           1536  True
  8     14             1792           1792  True
```

Every worker sends exactly 2(P−1)/P · N elements: 1024, 1536, 1792 of N = 1024 for P = 2, 4, 8, approaching 2N. The simulation moves chunks between list entries step by step, so the count is a measurement of what the algorithm does, not just the formula repeated.

Now time. Take gradients of a 7-billion-parameter model in 2-byte format, N = 14 GB, and two assumed link speeds (assumptions for illustration, not specific hardware): 100 GB/s and 12.5 GB/s.

```python
N = 14e9
print(f"{'P':>4} {'link GB/s':>10} {'ring (s)':>9} {'naive root (s)':>15}")
for bw in (100e9, 12.5e9):
    for P in (8, 64, 512):
        print(f"{P:>4} {bw/1e9:>10.1f} {allreduce_time(N, P, bw):>9.3f} {naive_allreduce_time(N, P, bw):>15.1f}")
```

Expected output:

```text
   P  link GB/s  ring (s)  naive root (s)
   8      100.0     0.245             2.0
  64      100.0     0.276            17.6
 512      100.0     0.279           143.1
   8       12.5     1.960            15.7
  64       12.5     2.205           141.1
 512       12.5     2.236          1144.6
```

The ring time barely moves between 8 and 512 workers (0.245 s to 0.28 s on the fast link), while the naive scheme grows linearly. A per-step cost of 0.28 s only hurts if the compute per step is not much larger; frameworks start the all-reduce of the last layers' gradients (the backward pass produces them first) while it is still computing the gradients of the earlier layers, which hides most of the communication.

### Step 4: ZeRO memory arithmetic

```python
from sharding_mem import model_state_bytes_per_param, per_gpu_state_gb

psi, nd = 7.5e9, 64
print(f"Psi = 7.5B, Nd = 64 data-parallel ranks (the example in the ZeRO paper)")
for stage in range(4):
    gb = psi * model_state_bytes_per_param(stage, nd) / 1e9
    print(f"  ZeRO stage {stage}: {gb:7.2f} GB of model state per GPU")

print("\n7B model, 80 GB GPUs, model state only:")
for stage, dp in [(0, 8), (1, 8), (2, 8), (3, 8), (3, 2)]:
    gb = per_gpu_state_gb(7e9, stage, dp)
    print(f"  stage {stage}, {dp} ranks: {gb:6.1f} GB  {'fits' if gb < 80 else 'does NOT fit'}")
```

Expected output:

```text
Psi = 7.5B, Nd = 64 data-parallel ranks (the example in the ZeRO paper)
  ZeRO stage 0:  120.00 GB of model state per GPU
  ZeRO stage 1:   31.41 GB of model state per GPU
  ZeRO stage 2:   16.64 GB of model state per GPU
  ZeRO stage 3:    1.88 GB of model state per GPU

7B model, 80 GB GPUs, model state only:
  stage 0, 8 ranks:  112.0 GB  does NOT fit
  stage 1, 8 ranks:   38.5 GB  fits
  stage 2, 8 ranks:   26.2 GB  fits
  stage 3, 8 ranks:   14.0 GB  fits
  stage 3, 2 ranks:   56.0 GB  fits
```

The first block reproduces the example in the ZeRO paper (120, 31.4, 16.6 and 1.9 GB). For the second: plain data parallel needs 112 GB per GPU and cannot work on an 80 GB card at any scale, whereas stage 3 over 8 ranks needs 14 GB. Stage 3 over 2 ranks needs 56 GB, which fits on paper, but leaves only 24 GB for activations.

To see that sharding the optimizer changes nothing numerically, here is a miniature of stages 1 and 2: four "ranks" each hold a quarter of Adam's m and v, update only their quarter of the parameters from the averaged gradient, and the slices are put back together (the all-gather). We compare it with an unsharded Adam step and with `torch.optim.Adam`:

```python
from sharding_mem import ShardedAdam, adam_update

rng = np.random.default_rng(0)
n, ranks = 1000, 4
p_sharded = rng.normal(size=n)
p_full, m, v = p_sharded.copy(), np.zeros(n), np.zeros(n)
tp = torch.nn.Parameter(torch.tensor(p_sharded.copy()))
topt = torch.optim.Adam([tp], lr=1e-2)

sh = ShardedAdam(n, ranks, lr=1e-2)
for t in range(1, 11):
    grads = [rng.normal(size=n) for _ in range(ranks)]         # one gradient per rank
    p_sharded = sh.step(p_sharded, grads)
    avg = np.mean(grads, axis=0)
    adam_update(p_full, avg, m, v, t, lr=1e-2)
    tp.grad = torch.tensor(avg)
    topt.step()

print("sharded == unsharded Adam, bit for bit:", np.array_equal(p_sharded, p_full))
print("max difference to torch.optim.Adam:", f"{np.abs(p_sharded - tp.detach().numpy()).max():.1e}")
print("optimizer-state elements per rank:", sh.state_elements_per_rank(), "vs unsharded", 2 * n)
```

Expected output:

```text
sharded == unsharded Adam, bit for bit: True
max difference to torch.optim.Adam: 4.4e-16
optimizer-state elements per rank: [500, 500, 500, 500] vs unsharded 2000
```

Each rank stores a quarter of the optimizer state (500 of 2000 numbers) and the result is identical.

### Step 5: the pipeline bubble

```python
from parallel_sched import bubble_fraction, simulate_pipeline

p = 4
print(f"{p} stages, forward and backward cost 1 unit per micro-batch")
print(f"{'m':>4} {'makespan':>9} {'bubble (sim)':>13} {'(p-1)/(m+p-1)':>14}")
for m in (1, 4, 8, 32):
    r = simulate_pipeline(p, m, "gpipe")
    print(f"{m:>4} {r['makespan']:>9.0f} {r['bubble']:>13.3f} {bubble_fraction(p, m):>14.3f}")

g, f = simulate_pipeline(4, 8, "gpipe"), simulate_pipeline(4, 8, "1f1b")
print("\nsame makespan:", g["makespan"] == f["makespan"], "| bubble", round(g["bubble"], 3), round(f["bubble"], 3))
print("peak stored micro-batches per stage, GPipe:", g["peak_activations"])
print("peak stored micro-batches per stage, 1F1B :", f["peak_activations"])
```

Expected output:

```text
4 stages, forward and backward cost 1 unit per micro-batch
   m  makespan  bubble (sim)  (p-1)/(m+p-1)
   1         8         0.750          0.750
   4        14         0.429          0.429
   8        22         0.273          0.273
  32        70         0.086          0.086

same makespan: True | bubble 0.273 0.273
peak stored micro-batches per stage, GPipe: [8, 8, 8, 8]
peak stored micro-batches per stage, 1F1B : [4, 3, 2, 1]
```

With m = 1 the pipeline is idle three quarters of the time. At m = 32 the bubble is 8.6 percent. The simulation respects every dependency (a stage runs an operation only after its inputs exist), and its bubble matches (p−1)/(m+p−1) exactly. 1F1B has the same bubble and the same total time as GPipe but stores at most 4, 3, 2, 1 micro-batches' activations per stage instead of 8.

### Step 6: tensor parallelism, checked

```python
from parallel_sched import mlp_reference, mlp_tensor_parallel, mlp_wrong_split

rng = np.random.default_rng(0)
Xa, A, B = rng.normal(size=(5, 8)), rng.normal(size=(8, 32)), rng.normal(size=(32, 8))
ref = mlp_reference(Xa, A, B)
for t in (2, 4, 8):
    err = np.abs(mlp_tensor_parallel(Xa, A, B, t) - ref).max()
    print(f"column/row split over {t} ranks: max error {err:.1e}")
print("split A by rows instead (wrong):  max error", round(float(np.abs(mlp_wrong_split(Xa, A, B, 4) - ref).max()), 2))
```

Expected output:

```text
column/row split over 2 ranks: max error 3.6e-15
column/row split over 4 ranks: max error 7.1e-15
column/row split over 8 ranks: max error 1.1e-14
split A by rows instead (wrong):  max error 8.7
```

Column-then-row splitting is exact up to rounding; the row split of A, which applies GELU to partial sums, is simply a different function.

### Step 7: activation checkpointing

ZeRO shards the training state, not the activations (the common mistake below). Activations are what autograd saves in the forward pass so the backward pass can use them; [9.2 Step 8](../../09-architectures/02-modern-cnns-and-resnets/README.md) measures them for a CNN. **Activation checkpointing** (recomputation) keeps only the input of each *segment* of layers and recomputes the interior during backward. `torch.utils.checkpoint.checkpoint` does this for any function. The code is in [`src/act_checkpoint.py`](src/act_checkpoint.py): a stack of residual MLP blocks, with `torch.autograd.graph.saved_tensors_hooks` counting what is saved (parameters excluded, each storage once).

```python
from act_checkpoint import (Stack, best_segments, grads, peak_estimate, saved_after_forward, stored_units)

torch.manual_seed(0)
plain = Stack(16, segments=0)
ckpt = Stack(16, segments=4)
ckpt.load_state_dict(plain.state_dict())
x = torch.randn(32, 64)
g_plain, gx_plain = grads(plain, x)
g_ckpt, gx_ckpt = grads(ckpt, x)
print("same parameter gradients:", torch.allclose(g_plain, g_ckpt, atol=1e-6), "| same input gradient:", torch.allclose(gx_plain, gx_ckpt, atol=1e-6))
print("block forward executions per training step: plain", plain.forward_calls(), " checkpointed", ckpt.forward_calls())
for k in (0, 4):
    info = saved_after_forward(16, k)[0]
    print(f"segments={k}: {info['tensors']:>3} tensors, {info['bytes']:>9,} bytes saved after the forward pass")
```

Expected output:

```text
same parameter gradients: True | same input gradient: True
block forward executions per training step: plain 16  checkpointed 32
segments=0:  96 tensors, 1,314,816 bytes saved after the forward pass
segments=4:   4 tensors,    32,768 bytes saved after the forward pass
```

The gradients are the same (the recomputation is deterministic here; with dropout you must restore the random state, which `checkpoint` does by default). The cost is one extra forward pass of every block: 16 blocks run 32 times, so a step costs about 4/3 of a normal one (forward 1 + backward 2 becomes 1 + 1 + 2).

How many segments? With k segments of n/k layers, the kept inputs cost k and the one segment being recomputed costs n/k, so the total k + n/k is smallest at k = √n: **O(√n) memory for the price of one extra forward pass** ([Chen et al. 2016](#references)). When one block saves u times the memory of its input, the optimum moves to √(n·u). Measured on 64 blocks:

```python
n = 64
u = saved_after_forward(1, 0)[0]["bytes"]                     # bytes one block saves
b = saved_after_forward(1, 1)[0]["bytes"]                     # bytes of one segment input
print(f"one block saves {u:,} bytes, its input is {b:,} bytes: ratio {u / b:.1f}")
print(f"{'segments':>8} {'measured peak':>14} {'model':>10}")
for k in (1, 2, 4, 8, 16, 32, 64):
    print(f"{k:>8} {peak_estimate(n, k):>14,} {stored_units(n, k, u, b):>10,.0f}")
print("no checkpointing:", f"{saved_after_forward(n, 0)[0]['bytes']:,}", " best k by the model:", best_segments(n, u, b))
```

Expected output:

```text
one block saves 82,176 bytes, its input is 8,192 bytes: ratio 10.0
segments  measured peak      model
       1      5,267,456  5,267,456
       2      2,646,016  2,646,016
       4      1,347,584  1,347,584
       8        722,944    722,944
      16        459,776    459,776
      32        426,496    426,496
      64        606,464    606,464
no checkpointing: 5,259,264  best k by the model: 32
```

The model (kept inputs plus one recomputed segment) reproduces the measured peak to the byte. One block saves ten times the memory of its input, so the optimum is near √(64 · 10) ≈ 25 segments, and 32 is the best of the values tried: 426 KB against 5.26 MB without checkpointing, a twelvefold saving. With a single segment checkpointing saves nothing (the whole stack is recomputed at once, and the input is kept as well), and with 64 segments the kept inputs dominate. The saved-tensor counts after the forward pass above (96 against 4) show the same thing from the other side. In real frameworks you wrap each Transformer block (as `torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)`), which is the k = n choice with a large u, and trade about a third more compute for the memory that lets a larger batch or longer sequence fit.

### Step 8: parallelism for serving, and for sequences too long for one device

Everything so far split *training*. Two more splits matter when you serve a model.

**Replicas.** The simplest way to serve more users is to run more copies of the model behind one queue. A replica needs no communication with the others, so capacity grows linearly with their number. A single request is no faster, though: it is served by one replica, and its latency has a floor at the service time. What more replicas buy is less waiting. [`src/sequence_parallel.py`](src/sequence_parallel.py) simulates 1 to 16 replicas with an average service time of 0.5 s (exponential, so some requests are slow), each fed at 60 percent of its capacity, and puts next to it what tensor parallelism does to one request: the parallel 95 percent of the work shrinks with the degree, the serial part does not, and each extra rank adds 20 ms of communication.

```python
from sequence_parallel import simulate_replicas, tensor_parallel_latency

print(f"{'replicas':>8} {'capacity req/s':>15} {'throughput':>11} {'median latency':>15} {'p95 latency':>12}")
for n in (1, 2, 4, 8, 16):
    r = simulate_replicas(n, rate_per_s=0.6 * n / 0.5, service_s=0.5)
    print(f"{n:>8} {r['capacity']:>15.1f} {r['throughput']:>11.2f} {r['p50']:>14.2f}s {r['p95']:>11.2f}s")
print()
print("one 0.5 s request split over t devices (tensor parallel):")
print("  " + "   ".join(f"t={t}: {tensor_parallel_latency(0.5, t):.3f} s" for t in (1, 2, 4, 8, 16)))
```

Expected output:

```text
replicas  capacity req/s  throughput  median latency  p95 latency
       1             2.0        1.21           0.90s        3.87s
       2             4.0        2.42           0.59s        2.25s
       4             8.0        4.83           0.45s        1.68s
       8            16.0        9.65           0.38s        1.53s
      16            32.0       19.24           0.35s        1.50s

one 0.5 s request split over t devices (tensor parallel):
  t=1: 0.500 s   t=2: 0.283 s   t=4: 0.204 s   t=8: 0.224 s   t=16: 0.355 s
```

Capacity and throughput scale with the number of replicas. Latency improves from 0.9 s to a floor near 0.35 s, the median of the service time itself, as queueing disappears; more replicas cannot go below it. Splitting a request across devices does lower its latency, from 0.5 s to a best of about 0.20 s at four devices, and then gets worse as communication outgrows the saving: that is Amdahl's law with a communication term. Replicas answer "how many users", tensor parallelism "how fast for one user", and large models need the second just to fit in memory, so real deployments use both: tensor-parallel groups as the replicas.

**Context (sequence) parallelism.** For very long prompts the attention scores for one layer are n × n and the keys and values grow with n, so a single device runs out of memory before it runs out of patience. The sequence itself can be split: each device holds a chunk of the queries and one chunk of the keys and values, and the key-value chunks travel around a ring so that every query chunk meets every key chunk ([Liu et al. 2023](#references), "ring attention"). Nothing needs the whole n × n matrix: each meeting produces a partial result, and the partial results are combined with the online-softmax rule of [12.10](../../12-llms/10-long-context/README.md) (Step 8): keep, for each query row, the running maximum m, the sum l of exp(s − m) and the unnormalised output o, and when two partial results are merged rescale each to the larger maximum. The merge is exact, and it does not matter in which order the chunks arrive.

```python
import torch
from sequence_parallel import attention_reference, ring_attention

torch.manual_seed(0)
q, k, v = (torch.randn(2, 4, 96, 16, dtype=torch.float64) * 3 for _ in range(3))      # large scores on purpose
print(f"{'devices':>7} {'causal':>7} {'max |ring - full|':>18} {'score piece':>12} {'full matrix':>12} {'KV chunks sent':>15} {'chunk pairs computed':>21}")
for causal in (False, True):
    ref = attention_reference(q, k, v, causal)
    for devices in (2, 3, 4):
        out, st = ring_attention(q, k, v, devices, causal)
        print(f"{devices:>7} {causal!s:>7} {(out - ref).abs().max().item():>18.1e} {st['largest_score_piece']:>12,} {st['full_scores']:>12,} "
              f"{st['kv_chunks_sent_per_device']:>15d} {st['chunk_pairs_computed']:>12d} of {st['chunk_pairs_total']}")
```

Expected output:

```text
devices  causal  max |ring - full|  score piece  full matrix  KV chunks sent  chunk pairs computed
      2   False            1.8e-14        2,304        9,216               1            4 of 4
      3   False            1.2e-14        1,024        9,216               2            9 of 9
      4   False            1.2e-14          576        9,216               3           16 of 16
      2    True            8.0e-15        2,304        9,216               1            3 of 4
      3    True            7.1e-15        1,024        9,216               2            6 of 9
      4    True            8.9e-15          576        9,216               3           10 of 16
```

The result equals full attention to rounding error for every device count and for both masks. Each device holds a score piece 1/D² of the full matrix at a time and sends D − 1 key-value chunks. With a causal mask the chunks from the future are skipped: roughly half of the chunk pairs need no computation, but they still have to be passed along the ring for the devices after them, so the saving is in arithmetic, not in communication. In practice the transfer of the next chunk is overlapped with the computation on the current one, so a fast enough interconnect hides it, and the cost is the one all-reduce-style methods have: it needs the bandwidth.

### Step 9: asynchronous SGD and stale gradients

Steps 1 to 8 used **synchronous** training: every worker computes a gradient on the *same* weights, the gradients are averaged (an all-reduce), and one update is applied. The slowest worker sets the pace. **Asynchronous** training removes the wait. A **parameter server** keeps the weights; a worker reads them, computes a gradient and sends it back, and the server applies it at once, whatever the other workers are doing. Nobody waits, but the gradient that arrives was computed on weights that have since moved: it is **stale** by τ updates, where τ is about the number of other updates applied while the worker was busy (with W equal workers, about W − 1).

The mechanism is easiest to see on a single number. Minimize f(x) = c·x²/2 with the update `x ← x − lr · c · x_stale`, where `x_stale` is the iterate from τ steps ago. For τ = 0 this is gradient descent, stable when `lr · c < 2`. With delay it is stable only when `lr · c < 2 sin(π / (2(2τ + 1)))`, which shrinks quickly: about 1.0 for τ = 1, 0.45 for τ = 3, 0.21 for τ = 7. The code is in [`src/async_sgd.py`](src/async_sgd.py).

```python
import numpy as np, torch
torch.set_num_threads(1)
from async_sgd import (delayed_gd_quadratic, digits_split, lr_schedule, stability_limit, train_batch_lr, train_with_staleness)

print("tau  stability limit on lr*c   |x| after 400 steps at 0.9x the limit   at 1.1x the limit")
for tau in [0, 1, 3, 7]:
    lim = stability_limit(1.0, tau)
    low, high = (abs(delayed_gd_quadratic(1.0, tau, f * lim, 400)[-1]) for f in (0.9, 1.1))
    print(f"{tau:>3}  {lim:>22.3f}   {low:>34.1e}   {high:>17.1e}")
```

Expected output:

```text
tau  stability limit on lr*c   |x| after 400 steps at 0.9x the limit   at 1.1x the limit
  0                   2.000                              1.7e-39             4.7e+31
  1                   1.000                              8.3e-11             2.2e+08
  3                   0.445                              1.4e-05             2.6e+03
  7                   0.209                              1.9e-02             1.0e+01
```

At 0.9 of the limit every case settles (the larger τ, the slower: 1.9e-2 left after 400 steps at τ = 7), and at 1.1 of the limit every case grows without bound, from 1e+31 at τ = 0 to 10 at τ = 7 (it has not had time to grow as far, but it is growing). The formula's limit falls from 2.0 to 0.21 as the delay goes from 0 to 7 steps, so the largest stable learning rate is about ten times smaller.

The same thing happens in a network. We train the 64-32-10 digit classifier with plain SGD for 300 updates, with each gradient computed on the weights from τ updates earlier (τ = 0 is ordinary synchronous SGD), and report the final training loss. A value above 2.3 is no better than guessing (ln 10).

```python
Xtr_a, ytr_a, _, _ = digits_split()
lrs = [0.05, 0.2, 0.5, 1.0]
print("tau   " + "".join(f"lr={lr:<7}" for lr in lrs))
for tau in [0, 3, 7, 15]:
    row = "".join(f"{train_with_staleness(Xtr_a, ytr_a, tau, lr)[0]:<10.3f}" for lr in lrs)
    print(f"{tau:>3}   {row}")
```

Expected output:

```text
tau   lr=0.05   lr=0.2    lr=0.5    lr=1.0    
  0   0.732     0.189     0.099     0.066     
  3   0.736     0.196     0.862     45.632    
  7   0.741     1.376     44.809    120.401   
 15   0.759     31.087    80.251    239.044   
```

Each row's best learning rate drops as τ grows. Synchronous SGD (τ = 0) improves all the way to lr = 1.0 (loss 0.066). With τ = 3 the loss at lr = 0.2 is about the same as synchronous (0.196 against 0.189), at 0.5 it is worse (0.862) and at 1.0 it has diverged (45.6). With τ = 7 the stable range ends before 0.5, and with τ = 15 even 0.2 diverges, while the slow lr = 0.05 column is nearly unchanged (0.73 to 0.76), because small steps hardly move the weights while the gradient waits. Staleness does not make the best achievable loss worse so much as it forces smaller steps, which is where the speed-up goes.

Two checks on the simulator: with τ = 0 it is exactly synchronous SGD (the tests compare weights to the last bit), and with a large τ and a high learning rate the loss blows up as above.

**When asynchronous training is used, and why it lost.** It helps when workers are *heterogeneous* or *stragglers* are common (preemptible machines, mixed hardware, slow networks), because nobody waits. It costs you reproducibility (the result depends on timing), and the stale gradients force a lower learning rate or damping that eat much of the speed-up. On clusters with fast links and uniform accelerators, a ring all-reduce (Step 3) is so cheap that the synchronous step is rarely slower than the asynchronous one by enough to matter, and synchronous training is exactly equal to large-batch SGD (Step 1), which is far easier to reason about. That is why synchronous all-reduce became the default for large runs.

### Step 10: batch size and the learning rate

Data parallelism makes the global batch larger (Step 2): with K workers and a per-worker batch b, one step uses K·b examples. Fewer, bigger steps are only faster if each step makes as much progress. The usual rule is **linear scaling**: when the batch is multiplied by k, multiply the learning rate by k. The reason: k small steps with the same gradient direction move the weights by k·lr·g; one large-batch step has a gradient of similar size, so it needs k times the rate to cover the same ground. The rule is an approximation (it assumes the small-batch steps would have pointed in about the same direction), and the very beginning of training, when gradients change fast, needs care: **warmup** raises the rate from zero to its target over the first steps.

The test below trains the 64-32-10 network on 1,200 digits for 40 epochs, starting from batch 16 with lr 0.1. For each batch size it tries three recipes: the same lr, the scaled lr, and the scaled lr with a 30-step warmup. It reports the **steps until the training loss first falls below 0.5** (fewer is faster; "never" means it was not reached), and the test accuracy at the end.

```python
Xtr_b, ytr_b, Xte_b, yte_b = digits_split()
print(f"{'batch':>5}  {'recipe':<16}{'lr':>6}  {'steps to loss<0.5':>18}  {'test acc':>9}")
for B in [16, 64, 256, 600]:
    for name, scale, warm in [("same lr", False, 0), ("linear scaling", True, 0), ("scaling + warmup", True, 30)]:
        lr = 0.1 * (B / 16 if scale else 1)
        r = train_batch_lr(Xtr_b, ytr_b, Xte_b, yte_b, B, lr, warmup_steps=warm, epochs=40)
        steps = "never" if r["steps_to_target"] is None else r["steps_to_target"]
        print(f"{B:>5}  {name:<16}{lr:>6.2f}  {str(steps):>18}  {r['test_acc']:>9.3f}")
```

Expected output:

```text
batch  recipe              lr   steps to loss<0.5   test acc
   16  same lr           0.10                 216      0.978
   16  linear scaling    0.10                 216      0.978
   16  scaling + warmup  0.10                 232      0.978
   64  same lr           0.10                 212      0.958
   64  linear scaling    0.40                  56      0.975
   64  scaling + warmup  0.40                  69      0.975
  256  same lr           0.10               never      0.911
  256  linear scaling    1.60                  28      0.973
  256  scaling + warmup  1.60                  44      0.975
  600  same lr           0.10               never      0.802
  600  linear scaling    3.75               never      0.204
  600  scaling + warmup  3.75               never      0.082
```

For batch 64 the same learning rate takes 212 steps to reach the target; scaling by 4 takes 56, close to the 4-fold reduction the rule predicts. At batch 256 the unscaled run never gets there in 40 epochs (final test accuracy 0.911) and the scaled run needs only 28 steps, about 8 times fewer than at batch 16. The rule then fails: at batch 600, half the training set, the scaled lr 3.75 is too large for this network and training collapses (accuracy 0.2), and neither warmup nor the unscaled lr helps. With 1,200 examples a batch of 600 gives only 2 steps per epoch, so there is too little progress per epoch to reach the target in 40 epochs. Warmup did not help here; it made the runs slightly slower, as expected for a small network that trains stably from step one. Its job is to protect large networks at the start of training, where gradients change fast, and it did not need to do that here.

### Step 11: keep the accelerator fed

An accelerator that waits for data is a very expensive heater. The training loop has two parts that can overlap: **loading** a batch (reading, decoding, augmenting on the CPU) and the **accelerator step** (forward, backward, update). In the simplest loop they take turns, so the accelerator idles for the whole load time. Four standard remedies: **more loader workers** (several batches in preparation at once), **prefetching** (a queue so the next batches are ready when the step ends), **caching** decoded items (pay the decode once, not every epoch) and **overlapping** the two parts (the first two together).

The code is in [`src/keep_fed.py`](src/keep_fed.py). Here the dataset's `__getitem__` sleeps 2 ms to stand in for decoding, so a batch of 16 takes about 32 ms to load; the accelerator step is a 30 ms sleep. Loading uses threads, which is enough because a sleeping thread does not hold the interpreter lock; real Python decoding would use processes (`DataLoader(num_workers=...)`), which this environment may forbid, so we do not depend on them. Times are wall-clock and vary from run to run, so the block below prints comparisons rather than raw times.

```python
from keep_fed import SlowDataset, run_epochs

runs = {name: run_epochs(SlowDataset(256, 0.002), batch=16, step_s=0.03, epochs=1, **kw)
        for name, kw in [("no workers", dict(workers=0)), ("1 worker", dict(workers=1)), ("2 workers", dict(workers=2)),
                         ("4 workers, prefetch 8", dict(workers=4, prefetch=8))]}
base = runs["no workers"]
print(f"{'loader':<24}{'waits over 40% of the time':>28}{'waits under 20%':>17}{'throughput over 1.4x':>22}")
for name, r in runs.items():
    print(f"{name:<24}{str(r['wait_fraction'] > 0.4):>28}{str(r['wait_fraction'] < 0.2):>17}{str(r['throughput'] > 1.4 * base['throughput']):>22}")

cached = SlowDataset(256, 0.002, cache=True)
first, second = (run_epochs(cached, batch=16, step_s=0.03, epochs=1, workers=0) for _ in range(2))
print(f"\ncached: epoch 1 waits over 40%: {first['wait_fraction'] > 0.4}; epoch 2 waits under 5%: {second['wait_fraction'] < 0.05}; decodes in total: {cached.decodes}")
```

Expected output:

```text
loader                    waits over 40% of the time  waits under 20%  throughput over 1.4x
no workers                                      True            False                 False
1 worker                                       False             True                  True
2 workers                                      False             True                  True
4 workers, prefetch 8                          False             True                  True

cached: epoch 1 waits over 40%: True; epoch 2 waits under 5%: True; decodes in total: 256
```

The loop's timings vary by machine and load, so the block prints comparisons; the numbers below are from one run of this code on the machine used to write the chapter.

With no workers the loop spends 54% of its time waiting for data; one worker brings that to 17%, because its 32 ms to load a batch is a little longer than the 30 ms step; two workers hide the loading almost entirely (the remaining 7% is mostly the very first batch, which nothing can overlap), and more workers or a deeper prefetch queue do not help further because the accelerator is now the bottleneck, which is the goal. Throughput doubles, from 244 to about 490 items per second. Caching removes the loading time altogether after the first epoch (wait fraction 0.00, no new decodes), at the price of memory for the decoded items, and the first epoch is still slow. The total never goes below the accelerator's own time (16 steps of 30 ms is 0.48 s): loading can only be hidden, not made faster than the step it overlaps with.

## Use it

PyTorch's `torch.distributed` provides the real all-reduce. The gloo backend runs on CPU, so we can launch 4 processes on this machine, have each hold a different vector, call `dist.all_reduce`, and compare with our simulated ring. The helper spawns the processes and takes a few seconds.

```python
import json
import subprocess
import sys

res = subprocess.run([sys.executable, "src/gloo_demo.py", "4"], capture_output=True, text=True, timeout=120)
info = json.loads(res.stdout.strip().splitlines()[-1])
print("processes:", info["world"], "| real all_reduce matches the local sum:", info["max_abs_error_vs_local_sum"] < 1e-5)

vecs = [torch.randn(96, generator=torch.Generator().manual_seed(r)).numpy() for r in range(4)]
ring, _ = ring_allreduce(vecs)
print("our ring all-reduce matches the sum:", all(np.allclose(r, np.sum(vecs, axis=0)) for r in ring))
```

Expected output:

```text
processes: 4 | real all_reduce matches the local sum: True
our ring all-reduce matches the sum: True
```

On a cluster of GPUs the same ideas are packaged as `DistributedDataParallel` (data parallel with gradient all-reduce overlapped with the backward pass), `FullyShardedDataParallel` (ZeRO-3 style sharding) and, in libraries such as Megatron-LM and DeepSpeed, tensor, pipeline and ZeRO combinations. This block needs several GPUs and a launcher, so it is not run, and the API names are those of PyTorch 2.x (check the current documentation):

```python
# no-run
# Launch with:  torchrun --nproc_per_node=8 train.py
import os
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

dist.init_process_group("nccl")                      # NCCL implements ring/tree all-reduce on GPUs
local_rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local_rank)

model = build_model().cuda()
model = DDP(model, device_ids=[local_rank])          # replicate; all-reduce gradients in buckets
# model = FSDP(model)                                # or: shard weights, gradients, optimizer state

sampler = DistributedSampler(dataset, shuffle=True)  # each rank gets a different shard of the data
loader = DataLoader(dataset, batch_size=16, sampler=sampler)   # global batch = 16 * world_size
for epoch in range(epochs):
    sampler.set_epoch(epoch)                         # reshuffle differently each epoch, same on all ranks
    for X, y in loader:
        loss = loss_fn(model(X.cuda()), y.cuda())
        loss.backward()                              # gradient all-reduce happens during this call
        opt.step()
        opt.zero_grad()
```

Note the effective batch size: 16 per rank times the world size. Scaling the learning rate accordingly, and warming it up, is part of the recipe ([Goyal et al. 2017](#references)). Seeding follows [14.1](../01-reproducibility/README.md) with one addition: the model must start identical on all ranks (same seed or a broadcast of rank 0's weights), and every rank must use the same shuffle seed, because each rank then takes a different, disjoint slice of that one order.

## Common mistakes

- **Expecting replicas to lower latency.** Replicas raise capacity and cut queueing; one request still takes the full service time. To make one request faster, split the model (tensor parallelism), accepting the communication.
- **Averaging gradients of unequal shards without weights.** The last shard is often smaller. Weight by shard size, or drop the remainder.
- **Expecting the same result as a single GPU with the same per-GPU batch size.** The global batch is K times larger, so the number of updates per epoch falls K-fold; scale the learning rate and warm up, and re-tune.
- **Using per-shard BatchNorm statistics and assuming equivalence.** Use synchronised BatchNorm or a per-example normalisation.
- **Giving all ranks the same data.** Without a distributed sampler every replica computes the same gradient and you have bought K times the cost for no gain.
- **Forgetting that ZeRO and FSDP save state memory, not activation memory.** Activations scale with the micro-batch and sequence length; reduce them with smaller micro-batches or recomputation (activation checkpointing, Step 7).
- **Ignoring the topology.** Tensor parallelism needs the fastest links (within a node); pipeline and data parallelism tolerate slower links between nodes. A placement that reverses this can leave GPUs idle waiting on the network.

## Summary

- Data parallelism with a mean loss computes exactly the large-batch gradient: ∇L = Σₖ (Bₖ/B) gₖ, a plain average for equal shards. It breaks for per-batch layers such as BatchNorm and needs weighting for unequal shards.
- Ring all-reduce sends 2(P−1)/P · N bytes per worker, independent of P in the limit, so the time is about 2N/W plus a latency term of 2(P−1)α.
- Mixed-precision Adam costs 16 bytes per parameter on each replica; ZeRO stages 1, 2, 3 shard optimizer state, then gradients, then weights across Nd ranks (4 + 12/Nd, 2 + 14/Nd and 16/Nd bytes per parameter), at the price of extra communication only in stage 3.
- A pipeline with p stages and m micro-batches idles a fraction (p−1)/(m+p−1) of the time; 1F1B keeps that bubble but stores fewer activations than GPipe.
- Tensor parallelism splits the first MLP matrix by columns and the second by rows, so a block needs a single all-reduce of its output; it needs fast links.
- Activation checkpointing keeps only segment inputs and recomputes the rest in backward: identical gradients, one extra forward pass (about 4/3 of the compute), and memory k + n/k in units of a layer, smallest at k = √n.
- Large runs combine all of these (3D parallelism); every technique has a communication cost you can compute before you buy the GPUs.
- Serving: replicas scale capacity linearly and cut queueing but leave a floor on latency; tensor parallelism lowers one request's latency until communication wins. Long sequences can be split across devices: ring attention merges per-chunk partial results with the online-softmax rule and equals full attention exactly.
- Asynchronous SGD applies each gradient as it arrives, so it is computed on weights τ updates old; the stable learning rate shrinks with τ (for a quadratic, lr·c < 2 sin(π / (2(2τ + 1)))). It suits stragglers and heterogeneous workers, but costs reproducibility, which is why synchronous all-reduce became the default.
- Scaling the learning rate linearly with the batch size keeps progress per epoch about the same up to a limit (here batch 256 of 1,200 examples), beyond which the rule fails; warmup protects the start of training for larger networks.
- Keep the accelerator fed: overlap loading with the step (workers, prefetch), cache decoded items, and measure the data-wait fraction; loading can be hidden but not made faster than the step.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Goyal, P., Dollár, P., Girshick, R., et al. (2017). Accurate, large minibatch SGD: training ImageNet in 1 hour. https://arxiv.org/abs/1706.02677
- Thakur, R., Rabenseifner, R., Gropp, W. (2005). Optimization of collective communication operations in MPICH. *International Journal of High Performance Computing Applications*, 19(1), 49-66.
- Patarasuk, P., Yuan, X. (2009). Bandwidth optimal all-reduce algorithms for clusters of workstations. *Journal of Parallel and Distributed Computing*, 69(2), 117-124.
- Rajbhandari, S., Rasley, J., Ruwase, O., He, Y. (2020). ZeRO: memory optimizations toward training trillion parameter models. *SC20*. https://arxiv.org/abs/1910.02054
- Zhao, Y., Gu, A., Varma, R., et al. (2023). PyTorch FSDP: experiences on scaling fully sharded data parallel. *Proceedings of the VLDB Endowment*, 16(12). https://arxiv.org/abs/2304.11277
- Huang, Y., Cheng, Y., Bapna, A., et al. (2019). GPipe: efficient training of giant neural networks using pipeline parallelism. *NeurIPS 2019*. https://arxiv.org/abs/1811.06965
- Shoeybi, M., Patwary, M., Puri, R., et al. (2019). Megatron-LM: training multi-billion parameter language models using model parallelism. https://arxiv.org/abs/1909.08053
- Narayanan, D., Harlap, A., Phanishayee, A., et al. (2019). PipeDream: generalized pipeline parallelism for DNN training. *SOSP 2019*. https://arxiv.org/abs/1806.03377 (the one-forward-one-backward schedule).
- PyTorch documentation. Distributed data parallel and `torch.distributed`. https://pytorch.org/docs/stable/distributed.html
- Chen, T., Xu, B., Zhang, C., Guestrin, C. (2016). Training deep nets with sublinear memory cost. https://arxiv.org/abs/1604.06174
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 12, "GPU RAM Requirements: Inference Versus Training" and Chapter 17, "Speeding Up Transformers" (overview, activation checkpointing).
- Huyen, C. (2025). *AI Engineering*, O'Reilly (training and serving at scale).
- Liu, H., Zaharia, M., Abbeel, P. (2023). Ring Attention with Blockwise Transformers for Near-Infinite Context. https://arxiv.org/abs/2310.01889
- Recht, B., Re, C., Wright, S., Niu, F. (2011). Hogwild!: a lock-free approach to parallelizing stochastic gradient descent. *NeurIPS 2011*.
- Dean, J., et al. (2012). Large scale distributed deep networks. *NeurIPS 2012*.
- Lakshmanan, V., Robinson, S., Munn, M. (2020). *Machine Learning Design Patterns*. O'Reilly. Chapter 4, "Model Training Patterns" (Distribution Strategy).
