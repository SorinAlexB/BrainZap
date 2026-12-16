# 14.5 Distributed training

> Track: **Deep** · Time: ~170 min · Prerequisites: [8.8 Optimizers](../../08-deep-learning-core/08-optimizers/README.md), [14.4 GPU programming basics](../04-gpu-programming-basics/README.md), [14.1 Reproducibility](../01-reproducibility/README.md)
>
> You will be able to: show that data-parallel training with gradient averaging equals large-batch SGD (and when it does not), compute the traffic and time of an all-reduce, work out the per-GPU memory of ZeRO and FSDP, explain how pipeline and tensor parallelism split a model that no longer fits on one device, see how stale gradients limit asynchronous SGD, tune the learning rate with the batch size, measure and fix a starved accelerator, place tensor, pipeline and data parallelism on a real cluster's NVLink and network, turn MFU into days and GPU-hours, launch a multi-node DeepSpeed job on Slurm that survives time limits, pick DDP bucket sizes and a sharding strategy (FSDP, HSDP, ZeRO++, offload), split long sequences with sequence and context parallelism, set a checkpoint interval from the failure rate, and benchmark scaling honestly.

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

### From one node to a cluster

The cost formulas above have a bandwidth W in them, and on a real cluster there is not one W but two, an order of magnitude apart. Inside a node of eight GPUs, NVLink and NVSwitch connect every GPU to every other at around 450 GB/s in each direction (H100 generation, round datasheet figure as of 2026; newer generations roughly double it). Between nodes, traffic leaves through network cards, typically one 400 Gb/s InfiniBand or RoCE card per GPU, which is 50 GB/s. A collective is only as fast as the slowest link it crosses, so where each parallel group sits matters as much as its size.

Three consequences shape every large run:

- **Collectives are hierarchical.** NCCL, the library that implements all-reduce, all-gather and reduce-scatter on NVIDIA GPUs, does not run one long ring through all GPUs. It reduces inside each node over NVLink first, then runs one ring (or tree) per local GPU index across nodes, each on its own network card (a "rail"), then gathers inside the node again. Each card then carries only 1/8 of the buffer. Step 12 computes the gain.
- **Groups are placed by bandwidth need.** Tensor parallelism talks four times per layer per micro-batch, so its group stays inside one node (t ≤ 8). Pipeline stages exchange only one activation per micro-batch at each boundary and tolerate the network. Data parallelism sends one gradient all-reduce per step and can overlap it with the backward pass. Megatron-LM numbers ranks with tensor parallelism innermost, so a TP group is always t neighbouring GPUs on one node.
- **Utilisation is the number to watch.** A training step needs about 6 FLOPs per parameter per token (2 forward, 4 backward). Dividing the FLOPs a run actually achieves by the cluster's peak gives model FLOPs utilisation (MFU). Well-tuned dense transformer runs report roughly 35 to 55 percent; a run at 15 percent is losing most of its money to communication, bubbles or a starved input pipeline. Step 13 turns MFU into days and GPU-hours.

```mermaid
flowchart TB
    subgraph N0[Node 0: 8 GPUs on NVLink, about 450 GB/s]
      direction LR
      T0[TP group: GPUs 0-3, stage 1 of 2] -->|"activations, point to point"| T1[TP group: GPUs 4-7, stage 2 of 2]
    end
    subgraph N1[Node 1: 8 GPUs on NVLink, about 450 GB/s]
      direction LR
      U0[TP group: GPUs 8-11, stage 1 of 2] -->|"activations, point to point"| U1[TP group: GPUs 12-15, stage 2 of 2]
    end
    T0 <-->|"gradient all-reduce over the network, 50 GB/s per card"| U0
    T1 <-->|"gradient all-reduce over the network, 50 GB/s per card"| U1
    SL[Slurm allocation: 2 nodes, one torchrun per node] -.->|"starts 8 processes on each node"| N0
    SL -.->|"starts 8 processes on each node"| N1
    X[A TP group split across nodes] -->|"4 all-reduces per layer on the slow link"| BAD[Step time several times longer]
    class T0,T1,U0,U1 service
    class N0,N1 infra
    class SL async
    class X,BAD risk
    classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
    classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
    classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
    classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
    classDef async fill:#FCE7F3,stroke:#BE185D,color:#831843
    classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
    classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*A 3D layout of 16 GPUs (t = 4, p = 2, d = 2): tensor parallelism stays on NVLink, pipeline stages pass activations inside the node, and only the data-parallel gradient all-reduce crosses the network.*

Two more ways to split appear in recent systems. **Expert parallelism** places the experts of a mixture-of-experts layer ([12.9](../../12-llms/09-mixture-of-experts/README.md)) on different GPUs and routes each token to its experts with an all-to-all exchange. **Context (sequence) parallelism** splits a long sequence across GPUs, as ring attention does in Step 8. Both add an axis to the layout, and the same rule applies: put the chattiest axis on the fastest links.

The libraries package these choices. **PyTorch** offers DDP and FSDP (now FSDP2, built on per-parameter sharded tensors) for data parallelism and ZeRO-3 style sharding. **DeepSpeed** implements the ZeRO stages, CPU and NVMe offload and pipeline parallelism behind a JSON config. **Megatron-LM** (and its library Megatron Core) implements tensor, pipeline, sequence, context and expert parallelism for transformers. On shared clusters these jobs are usually started by **Slurm**, a batch scheduler: you ask for nodes and GPUs, it allocates them, and its `srun` starts your launcher on each node. Step 15 builds such a launch.

## Build it

The code is in [`src/allreduce_sim.py`](src/allreduce_sim.py), [`src/sharding_mem.py`](src/sharding_mem.py), [`src/parallel_sched.py`](src/parallel_sched.py) and [`src/gloo_demo.py`](src/gloo_demo.py); Steps 12 to 15 add [`src/cluster_plan.py`](src/cluster_plan.py) and [`src/slurm_launch.py`](src/slurm_launch.py), and Steps 16 to 20 [`src/dist_practice.py`](src/dist_practice.py). "Workers" are list entries in one process: we count the traffic that would flow and check the arithmetic against single-worker computations.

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

### Step 12: a collective on a real cluster

The code for Steps 12 to 14 is in [`src/cluster_plan.py`](src/cluster_plan.py). We all-reduce the bf16 gradients of a 7-billion-parameter model (14 GB) on nodes of eight GPUs, with 450 GB/s NVLink inside a node and one 50 GB/s network card per GPU. The flat ring is limited by a single card at its node boundary; the hierarchical version reduces inside the node, then runs eight rings across nodes in parallel, one per card.

```python
from cluster_plan import flat_ring_time, hierarchical_allreduce_time

grad_bytes = 2 * 7e9                                 # bf16 gradients of a 7B model
print(f"{'nodes':>6}{'GPUs':>6}{'flat ring (s)':>15}{'hierarchical (s)':>18}{'speed-up':>10}")
for nodes in (2, 4, 8, 16, 32):
    flat = flat_ring_time(grad_bytes, nodes, 8, nic_gbs=50)
    hier = hierarchical_allreduce_time(grad_bytes, nodes, 8, nvlink_gbs=450, nic_gbs=50)
    print(f"{nodes:>6}{nodes * 8:>6}{flat:>15.3f}{hier:>18.3f}{flat / hier:>9.1f}x")
```

Expected output:

```text
 nodes  GPUs  flat ring (s)  hierarchical (s)  speed-up
     2    16          0.525             0.089      5.9x
     4    32          0.542             0.107      5.1x
     8    64          0.551             0.116      4.8x
    16   128          0.556             0.120      4.6x
    32   256          0.558             0.122      4.6x
```

The hierarchical all-reduce is about five times faster, and both barely grow with the number of nodes, as the ring formula promised. The flat ring tends to 2N/W = 0.56 s on the slowest link; the hierarchical one tends to 2·(7/8)·N/450 plus 2·(N/8)/50, which is 0.12 s. Real libraries reach a share of this bound (NCCL's own tests report "bus bandwidth" so you can compare it with the link speed), and the gap you measure is the first thing to check when a multi-node job is slower than expected.

### Step 13: utilisation and the training budget

```python
from cluster_plan import mfu, training_days, training_flops

print(f"7B model, 64 GPUs at 989 TFLOP/s peak, 400,000 tokens/s measured: MFU {mfu(7e9, 4e5, 64, 989):.2f}")
print(f"FLOPs to train 7B on 2T tokens: {training_flops(7e9, 2e12):.2e}")
print(f"{'GPUs':>6}{'MFU':>6}{'days':>8}{'GPU-hours':>12}")
for gpus, util in [(512, 0.40), (512, 0.20), (1024, 0.40), (1024, 0.30)]:
    days = training_days(7e9, 2e12, gpus, 989, util)
    print(f"{gpus:>6}{util:>6.2f}{days:>8.1f}{days * 24 * gpus:>12,.0f}")
```

Expected output:

```text
7B model, 64 GPUs at 989 TFLOP/s peak, 400,000 tokens/s measured: MFU 0.27
FLOPs to train 7B on 2T tokens: 8.40e+22
  GPUs   MFU    days   GPU-hours
   512  0.40     4.8      58,982
   512  0.20     9.6     117,964
  1024  0.40     2.4      58,982
  1024  0.30     3.2      78,643
```

The same run costs the same number of GPU-hours on 512 or 1,024 GPUs if utilisation holds; it finishes in half the time. Utilisation is what changes the bill: halving MFU doubles both the days and the GPU-hours. This is why teams measure MFU in the first hour of a run and why a 10-point MFU gain on a large run is worth weeks of engineering. (The 6·N·T rule counts only the matrix multiplications of the parameters; attention over long sequences adds more FLOPs, so careful reports state whether they include it.)

### Step 14: choosing a 3D layout and a ZeRO stage

First the simplest decision. With pure data parallelism, use the smallest ZeRO stage that fits, because each higher stage communicates more (stage 3 gathers the weights again in every forward and backward pass). Then a larger one: a 64-billion-parameter, 80-layer transformer on 16 nodes of 8 GPUs. `plan_3d` tries every legal (t, p, d): t must divide the number of heads, p the number of layers, and the global batch must split into micro-batches across the data-parallel replicas. For each layout it adds up compute (at 50 percent of peak inside the kernels), the pipeline bubble, the tensor-parallel all-reduces, the activations sent between stages and the gradient all-reduce, using NVLink for groups that fit in one node and the network otherwise.

```python
from cluster_plan import Cluster, Model, choose_zero_stage, plan_3d

for params, dp in [(7e9, 8), (70e9, 64), (70e9, 8)]:
    print(f"{params / 1e9:.0f}B over {dp} data-parallel ranks, 80 GB GPUs, 20 GB for activations: {choose_zero_stage(params, dp, 80, 20)}")

model = Model(layers=80, hidden=8192, heads=64, seq=4096)
cluster = Cluster(nodes=16, gpus_per_node=8, gpu_gb=80, peak_tflops=989, nvlink_gbs=450, nic_gbs=50)
layouts = plan_3d(model, cluster, global_batch=512)
print(f"\nmodel {model.params / 1e9:.1f}B parameters on {cluster.gpus} GPUs, global batch 512 x {model.seq} tokens, ZeRO-1")
print(f"{'tp':>3}{'pp':>4}{'dp':>4}{'GB/GPU':>8}{'fits':>6}{'step s':>8}{'bubble':>8}{'tp comm':>8}{'dp comm':>8}")
shown = layouts[:4] + [next(l for l in layouts if l.tp == 16), next(l for l in layouts if l.tp == 1 and l.pp == 1)]
for l in shown:
    print(f"{l.tp:>3}{l.pp:>4}{l.dp:>4}{l.mem_gb:>8.1f}{str(l.fits):>6}{l.step_s:>8.2f}"
          f"{l.parts['bubble']:>8.2f}{l.parts['tp']:>8.2f}{l.parts['dp']:>8.2f}")
best = layouts[0]
print(f"\nbest: tp={best.tp} pp={best.pp} dp={best.dp}; MFU {0.5 * best.parts['compute'] / best.step_s:.2f} "
      f"(the arithmetic alone would give 0.50)")
```

Expected output:

```text
7B over 8 data-parallel ranks, 80 GB GPUs, 20 GB for activations: stage 1
70B over 64 data-parallel ranks, 80 GB GPUs, 20 GB for activations: stage 3
70B over 8 data-parallel ranks, 80 GB GPUs, 20 GB for activations: stage 3 + CPU offload

model 64.4B parameters on 128 GPUs, global batch 512 x 4096 tokens, ZeRO-1
 tp  pp  dp  GB/GPU  fits  step s  bubble tp comm dp comm
  4   8   4    36.9  True   14.86    0.70    1.15    0.12
  2  16   4    59.7  True   14.88    1.50    0.38    0.01
  4   4   8    45.0  True   14.88    0.60    1.15    0.28
  4  16   2    32.9  True   14.88    0.75    1.15    0.00
 16   4   2    15.8  True   64.58    0.15   51.54    0.04
  1   1 128   355.0 False   17.92    0.00    0.00    5.11

best: tp=4 pp=8 dp=4; MFU 0.43 (the arithmetic alone would give 0.50)
```

Read the table from the bottom. Pure data parallelism needs 355 GB per GPU, so it does not fit at all: the 16 bytes per parameter of Adam state are the obstacle, as in Step 4. Tensor parallelism of 16 crosses the node boundary, and its 51 s of all-reduces on the network make the step four times slower; that is the failure the diagram warns about. The winners keep t at 2 or 4 inside a node, use 8 to 16 pipeline stages to cut memory, and leave a small data-parallel degree; their step times are within 0.2 percent of each other, so in practice you would pick the one with the most memory headroom and confirm with a short profiled run. Even the best layout loses about 14 percent of the step to the bubble and to communication, which is why the measured MFU (0.43) is below the kernels' 0.50. The model is deliberately simple (no overlap of the gradient all-reduce with the backward pass, no activation recomputation, equal stage times), so treat its numbers as a ranking, not a prediction.

### Step 15: launching on Slurm with a DeepSpeed config

The code is in [`src/slurm_launch.py`](src/slurm_launch.py). A common pattern runs one `torchrun` per node through `srun`; `torchrun` starts one process per GPU and sets `RANK`, `LOCAL_RANK` and `WORLD_SIZE` for each. All nodes meet at a rendezvous on the first host of the allocation. The other pattern asks Slurm for one task per GPU (`--ntasks-per-node=8`) and lets each process read `SLURM_PROCID`, `SLURM_LOCALID` and `SLURM_NTASKS`; both must produce the same ranks.

```python
import json

from slurm_launch import check_config, deepspeed_config, from_slurm, sbatch_script, torch_ranks

print(sbatch_script("llm-pretrain", nodes=2, gpus_per_node=8, hours=24, train="train.py --config ds_config.json"), end="")

ranks = [torch_ranks(n, g, nodes=2, gpus_per_node=8) for n in range(2) for g in range(8)]
print("global ranks unique and 0..15:", sorted(r["RANK"] for r in ranks) == list(range(16)))
print("node 1, GPU 3:", torch_ranks(1, 3, 2, 8))
print("same from SLURM_* (one task per GPU):",
      from_slurm({"SLURM_PROCID": "11", "SLURM_LOCALID": "3", "SLURM_NTASKS": "16", "SLURM_NODEID": "1"}))

cfg = deepspeed_config(world=16, micro_batch=2, grad_accum=16, stage=2, tp=2)
print("\n" + json.dumps(cfg, indent=1))
print("problems:", check_config(cfg, world=16, tp=2))
cfg["train_batch_size"] = 512                         # someone "fixes" the batch by hand, forgetting tp
print("problems after a hand edit:", check_config(cfg, world=16, tp=2))
```

Expected output:

```text
#!/bin/bash
#SBATCH --job-name=llm-pretrain
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=64
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
#SBATCH --output=%x-%j.out

trap 'touch "checkpoint_now"; scontrol requeue "$SLURM_JOB_ID"' USR1
head=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)

srun torchrun \
  --nnodes=$SLURM_NNODES \
  --nproc_per_node=8 \
  --rdzv_id=$SLURM_JOB_ID \
  --rdzv_backend=c10d \
  --rdzv_endpoint=$head:29500 \
  train.py --config ds_config.json &
wait
global ranks unique and 0..15: True
node 1, GPU 3: {'RANK': 11, 'LOCAL_RANK': 3, 'WORLD_SIZE': 16, 'NODE_RANK': 1}
same from SLURM_* (one task per GPU): {'RANK': 11, 'LOCAL_RANK': 3, 'WORLD_SIZE': 16, 'NODE_RANK': 1}

{
 "train_batch_size": 256,
 "train_micro_batch_size_per_gpu": 2,
 "gradient_accumulation_steps": 16,
 "bf16": {
  "enabled": true
 },
 "gradient_clipping": 1.0,
 "zero_optimization": {
  "stage": 2,
  "overlap_comm": true,
  "contiguous_gradients": true
 }
}
problems: []
problems after a hand edit: ['train_batch_size 512 != micro x accum x dp = 256']
```

Three details in the script prevent the most common failures. `--signal=B:USR1@300` asks Slurm to signal the batch shell five minutes before the time limit, and the trap tells the trainer to write a checkpoint and puts the job back in the queue, so a 30-day run survives 24-hour limits and preemptions; it only works if the trainer saves its full state (weights, optimizer, data position, random states) and resumes from it, as in [14.1](../01-reproducibility/README.md). Running `srun` in the background with `wait` lets the shell handle the signal at once instead of after the training ends. And the rendezvous uses the job id, so two jobs on the same nodes cannot join each other.

The DeepSpeed config holds the batch arithmetic that silently breaks recipes: the global batch is the micro-batch times the accumulation steps times the data-parallel degree, and with tensor parallelism of 2 on 16 GPUs that degree is 8, not 16. `check_config` catches the hand edit that would otherwise either fail at start-up or, worse, change the effective learning-rate schedule. In a training script the config is passed to `deepspeed.initialize`, which wraps the model, the optimizer and the ZeRO sharding; this needs GPUs and DeepSpeed installed, so it is not run:

```python
# no-run
import deepspeed

model_engine, optimizer, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(),
                                                     config="ds_config.json")
for batch in loader:
    loss = model_engine(batch)
    model_engine.backward(loss)       # handles loss scaling, gradient sharding and accumulation
    model_engine.step()               # steps only every gradient_accumulation_steps micro-batches
```

Mixed precision itself (why bf16 needs no loss scaling and fp16 does) is worked through in [14.4](../04-gpu-programming-basics/README.md).

### Step 16: gradient buckets and accumulation in DDP

The code for Steps 16 to 20 is in [`src/dist_practice.py`](src/dist_practice.py). `DistributedDataParallel` does not wait for the whole backward pass before communicating. It groups gradients into **buckets** (25 MB by default, the `bucket_cap_mb` argument) in roughly the reverse order of the forward pass, and launches an all-reduce for a bucket as soon as all its gradients are ready, so communication of the last layers overlaps the backward pass of the first. The bucket size is a trade-off: every all-reduce pays a fixed latency, so tiny buckets drown in latency, while one huge bucket cannot start until backward ends and so overlaps nothing. `ddp_step_time` simulates this with one communication stream.

```python
from dist_practice import accumulation_comm_share, ddp_step_time

# a 350M-parameter model: 192 gradient tensors, 700 MB of bf16 gradients, 0.2 s of backward,
# 64 GPUs on 12.5 GB/s links with 50 microseconds per message
tensors, total_bytes, backward_s = 192, 700e6, 0.2
sizes, times = [total_bytes / tensors] * tensors, [backward_s / tensors] * tensors
print(f"{'bucket MB':>10}{'step s':>8}")
for mb in (1, 5, 25, 100, 300, 700):
    print(f"{mb:>10}{ddp_step_time(sizes, times, mb * 1e6, 12.5, 50e-6, 64):>8.3f}")

print(f"\n8 accumulation steps, 0.5 s compute and 0.2 s all-reduce each: communication share "
      f"{accumulation_comm_share(0.2, 0.5, 8, no_sync=False):.2f} without no_sync, "
      f"{accumulation_comm_share(0.2, 0.5, 8, no_sync=True):.2f} with it")
```

Expected output:

```text
 bucket MB  step s
         1   1.321
         5   0.717
        25   0.294
       100   0.220
       300   0.248
       700   0.317

8 accumulation steps, 0.5 s compute and 0.2 s all-reduce each: communication share 0.29 without no_sync, 0.05 with it
```

The curve is U-shaped. With 1 MB buckets each of the 192 tensors is sent alone and the step takes six times longer than the backward pass; at 100 MB the all-reduce hides almost completely behind backward (0.22 s against 0.20 s of compute); with one 700 MB bucket nothing overlaps and the step is the sum of both. The default of 25 MB is a reasonable start, and it is worth sweeping on a new cluster.

**Gradient accumulation** runs several micro-batches before one optimizer step, to reach a large global batch on few GPUs. By default DDP would all-reduce after every micro-batch's backward pass, which is wasted work, because only the sum matters. Wrapping all but the last micro-batch in `with model.no_sync():` skips those all-reduces; in the example the communication share drops from 29 to 5 percent. FSDP has the same context manager, though skipping its reduce-scatter keeps unsharded gradients in memory for the accumulation.

### Step 17: choosing a sharding strategy (DDP, FSDP, HSDP, offload)

Fully sharding the training state over every GPU of a cluster (ZeRO-3, FSDP's `FULL_SHARD`) minimises memory but puts every weight all-gather and gradient reduce-scatter on the slow network, twice for the weights (forward and backward) and once for the gradients. **Hybrid sharding** (HSDP; FSDP's `HYBRID_SHARD`, or a 2D device mesh with FSDP2's `fully_shard`) shards inside a node and replicates across nodes: the gathers stay on NVLink, and only each GPU's 1/8 shard of the gradients is all-reduced over the network, as in the hierarchical all-reduce of Step 12.

```python
from dist_practice import sharding_strategy

for params in (7e9, 70e9):
    print(f"{params / 1e9:.0f}B on 8 nodes x 8 GPUs (450 GB/s NVLink, 50 GB/s per card)")
    for name in ("ddp", "full", "hybrid"):
        r = sharding_strategy(params, 8, 8, 450, 50, name)
        print(f"  {name:<7} state {r['state_gb']:>7.1f} GB/GPU   communication {r['comm_s']:>5.2f} s/step")
```

Expected output:

```text
7B on 8 nodes x 8 GPUs (450 GB/s NVLink, 50 GB/s per card)
  ddp     state   112.0 GB/GPU   communication  0.12 s/step
  full    state     1.8 GB/GPU   communication  0.83 s/step
  hybrid  state    14.0 GB/GPU   communication  0.14 s/step
70B on 8 nodes x 8 GPUs (450 GB/s NVLink, 50 GB/s per card)
  ddp     state  1120.0 GB/GPU   communication  1.16 s/step
  full    state    17.5 GB/GPU   communication  8.27 s/step
  hybrid  state   140.0 GB/GPU   communication  1.43 s/step
```

For the 7-billion-parameter model, plain DDP does not fit (112 GB of state per GPU), full sharding fits with room to spare but spends seven times as long communicating, and hybrid sharding fits in 14 GB at nearly DDP's communication cost. That is the usual choice for models from a few billion to a few tens of billions of parameters on multi-node clusters. For 70 billion parameters hybrid sharding no longer fits (140 GB), so you shard more widely, or add tensor and pipeline parallelism as in Step 14.

Three refinements push the same trade-off further. **ZeRO++** ([Wang et al. 2023](#references)) quantises the weights to int8 before the all-gather, keeps a secondary copy of the weights sharded inside each node so that backward gathers stay on NVLink, and quantises gradients before the reduce-scatter; together they cut cross-node traffic about fourfold. **ZeRO-Offload** ([Ren et al. 2021](#references)) keeps the fp32 optimizer state on the CPU and runs Adam there, which frees 12 of the 16 bytes per parameter on the GPU, at the cost of moving gradients and weights over PCIe every step: with roughly 64 GB/s per direction (PCIe 5.0 x16), a 7-billion-parameter model's 14 GB of gradients takes about 0.2 s each way, acceptable for fine-tuning on a few GPUs, rarely for pretraining. **ZeRO-Infinity** ([Rajbhandari et al. 2021](#references)) extends the offload to NVMe drives. In FSDP2, wrapping each transformer block with `fully_shard` and then the root model sets the granularity of gathers: one block's weights are materialised at a time, and the next block's gather is prefetched while the current one computes.

### Step 18: sequences too long for one GPU's activations

Tensor parallelism splits most of a layer's activations, but not those of the layer norms, dropout and residual inputs, which every TP rank keeps in full. **Sequence parallelism** in Megatron-LM ([Korthikanti et al. 2022](#references)) splits those along the sequence dimension and replaces each all-reduce with a reduce-scatter followed by an all-gather, which moves the same number of bytes. So it saves memory for free.

When even that is not enough, the sequence itself is split across GPUs (**context parallelism**). Two designs compete. Ring attention (Step 8) passes key and value chunks around a ring and overlaps each transfer with the attention on the previous chunk. **DeepSpeed Ulysses** ([Jacobs et al. 2023](#references)) uses two all-to-all exchanges per attention: before attention each GPU trades its slice of the sequence for all positions of a subset of the heads, computes ordinary attention on those heads, then trades back.

```python
from dist_practice import activation_gb_per_layer, context_parallel_bytes

for sp in (False, True):
    gb = activation_gb_per_layer(seq=8192, batch=1, hidden=8192, tp=8, sequence_parallel=sp)
    print(f"tp=8, sequence parallel {str(sp):<5}: {gb:.2f} GB of activations per layer, {80 * gb:.0f} GB for 80 layers")

print("\n128k-token sequence, hidden 8192, 8 KV heads of 128 (GQA): GB sent per GPU per layer")
print(f"{'GPUs':>5}{'Ulysses':>9}{'ring':>7}")
for P in (2, 4, 8, 16, 32):
    u = context_parallel_bytes(131072, 1, 8192, 1024, P, "ulysses") / 1e9
    r = context_parallel_bytes(131072, 1, 8192, 1024, P, "ring") / 1e9
    print(f"{P:>5}{u:>9.2f}{r:>7.2f}")
```

Expected output:

```text
tp=8, sequence parallel False: 0.87 GB of activations per layer, 70 GB for 80 layers
tp=8, sequence parallel True : 0.29 GB of activations per layer, 23 GB for 80 layers

128k-token sequence, hidden 8192, 8 KV heads of 128 (GQA): GB sent per GPU per layer
 GPUs  Ulysses   ring
    2     1.21   0.27
    4     0.91   0.40
    8     0.53   0.47
   16     0.28   0.50
   32     0.15   0.52
```

Sequence parallelism cuts this layer's activations threefold, from 70 to 23 GB over 80 layers. For context parallelism the answer depends on the degree and on the attention layout. With grouped-query attention, keys and values are eight times smaller than queries, so a ring sends less at low degrees. The ring's traffic per GPU, though, levels off near the size of the full K and V, while Ulysses' traffic keeps shrinking as GPUs are added. Ulysses has a hard limit (the degree cannot exceed the number of KV heads unless they are replicated) and needs a fast all-to-all, which favours NVLink. The ring's sends overlap with compute and work over any number of GPUs. Large systems combine them: Ulysses inside a node, a ring across nodes.

### Step 19: failures, checkpoints and restarts

At scale, hardware failure is routine. Meta reported 419 unexpected interruptions in a 54-day period of Llama 3 405B pretraining on 16,384 H100 GPUs, about one every three hours, mostly from GPUs and their memory ([Llama Team 2024](#references)). A synchronous job stops when any rank fails, so the job's mean time between failures is a single GPU's divided by the number of GPUs. Each failure costs the restart time plus all the work since the last checkpoint. Young's rule ([Young 1974](#references)) sets the checkpoint interval at τ = √(2·C·M) for a blocking checkpoint time C and a mean time between failures M.

```python
from dist_practice import cluster_mtbf_hours, optimal_checkpoint_interval, useful_fraction

mtbf_h = cluster_mtbf_hours(gpu_mtbf_hours=48_000, gpus=16_384)
print(f"one failure every {mtbf_h:.1f} hours for the whole job")
M = mtbf_h * 3600
for name, ckpt_s in (("blocking save, 300 s", 300), ("async sharded save, 30 s blocking", 30)):
    tau = optimal_checkpoint_interval(ckpt_s, M)
    print(f"{name:<35} best interval {tau / 60:>5.1f} min, useful {useful_fraction(tau, ckpt_s, M, 600):.2f}"
          f" | every 4 h: useful {useful_fraction(4 * 3600, ckpt_s, M, 600):.2f}")
```

Expected output:

```text
one failure every 2.9 hours for the whole job
blocking save, 300 s                best interval  41.9 min, useful 0.72 | every 4 h: useful 0.24
async sharded save, 30 s blocking   best interval  13.3 min, useful 0.87 | every 4 h: useful 0.26
```

Checkpointing every 4 hours on this cluster keeps only about a quarter of the GPU time, because a failure every 2.9 hours throws away two hours on average. At Young's interval, 72 percent survives. Making the checkpoint mostly non-blocking (each rank writes its own shard, and the copy to storage happens in the background, as PyTorch's distributed checkpoint `torch.distributed.checkpoint` and its async save do) lets you checkpoint every 13 minutes and keep 87 percent. The rest of the gain comes from cutting the restart time: spare nodes held in reserve, health checks that drain a bad node before the job lands on it, and elastic launchers (`torchrun` with `--max-restarts`) that rejoin automatically. A checkpoint saved by 128 ranks under one layout must also load under another layout after a node is lost; sharded checkpoint formats store each tensor with its global shape and offsets so they can be resharded at load time.

```mermaid
flowchart LR
    RUN[Training steps on all ranks] -->|"every tau minutes"| SNAP[Each rank snapshots its shard to host memory]
    SNAP -->|"background upload, training continues"| STORE[(Checkpoint storage: shards plus layout metadata)]
    RUN -->|"GPU, link or host fails"| FAIL[Job stops on every rank]
    FAIL -->|"health check drains the bad node"| SPARE[Spare node joins the allocation]
    SPARE -->|"torchrun restarts, rendezvous again"| LOAD[Load latest complete checkpoint, reshard if the layout changed]
    STORE -->|"read shards"| LOAD
    LOAD -->|"resume data position and RNG state"| RUN
    PARTIAL[Upload interrupted mid-write] -->|"never marked complete, so skipped"| LOAD
    class RUN,SNAP service
    class STORE data
    class FAIL,PARTIAL risk
    class SPARE,LOAD infra
    classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
    classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
    classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
    classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
    classDef async fill:#FCE7F3,stroke:#BE185D,color:#831843
    classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
    classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*Recovery is a loop. A failure costs the work since the last complete checkpoint plus the time to get the ranks running again, so a good setup shortens both.*

### Step 20: is it scaling? Benchmarking a distributed run

Before a long run, measure throughput at several GPU counts with the same model and global batch (**strong scaling**), or with a fixed batch per GPU (**weak scaling**, which is what data parallelism usually does). Efficiency is the measured throughput divided by the smaller run's throughput scaled up linearly.

```python
from dist_practice import amdahl_serial_fraction, scaling_efficiency

measured = {8: 1.0e5, 16: 1.95e5, 32: 3.7e5, 64: 6.6e5, 128: 1.1e6}   # tokens/s, same global batch
for n, e in scaling_efficiency(measured, "strong").items():
    print(f"{n:>4} GPUs  {measured[n]:>9,.0f} tokens/s  efficiency {e:.2f}")
speedup = measured[128] / measured[8] * 8
print(f"speed-up on 128 GPUs {speedup:.0f}x; Amdahl's serial fraction {amdahl_serial_fraction(128, speedup):.4f}")
```

Expected output:

```text
   8 GPUs    100,000 tokens/s  efficiency 1.00
  16 GPUs    195,000 tokens/s  efficiency 0.97
  32 GPUs    370,000 tokens/s  efficiency 0.93
  64 GPUs    660,000 tokens/s  efficiency 0.82
 128 GPUs  1,100,000 tokens/s  efficiency 0.69
speed-up on 128 GPUs 88x; Amdahl's serial fraction 0.0036
```

Efficiency stays above 0.9 to 32 GPUs, then falls: at 128 GPUs nearly a third of the hardware is wasted. If you fit Amdahl's law to the result (treating the 8-GPU run as ideal), the serial part is only a third of a percent. That shows how little non-parallel work it takes to waste a third of a cluster, and why the fixes are about the step's structure: overlap communication (Step 16), shard differently (Step 17), raise the work per GPU with a larger micro-batch, or accept more accumulation steps.

How you measure matters as much as the formula. Discard the first steps, because they include CUDA context creation, memory allocator growth, `torch.compile` and NCCL's own warm-up. Synchronise the device before reading a clock. Report the median and spread of many steps, not one. Then look inside the step with the PyTorch profiler, which shows compute kernels and NCCL collectives on their own streams, so you can see whether communication overlaps or waits. For a bandwidth problem, check the collectives alone with nccl-tests and compare their bus bandwidth with the link speed; run with `NCCL_DEBUG=INFO` to confirm which transport (NVLink, InfiniBand, or a slow TCP fallback) NCCL chose. This needs GPUs, so it is not run:

```python
# no-run
import os
import torch
from torch.profiler import ProfilerActivity, profile, schedule

os.environ.setdefault("NCCL_DEBUG", "INFO")            # logs the transport and topology NCCL picked
sched = schedule(wait=5, warmup=5, active=5, repeat=1)  # skip warm-up steps, then record 5
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], schedule=sched,
             on_trace_ready=torch.profiler.tensorboard_trace_handler("./trace")) as prof:
    for step, batch in enumerate(loader):
        train_step(batch)
        prof.step()
        if step == 15:
            break
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15))   # look for nccl kernels
```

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
- **Running one flat ring across nodes.** A collective is limited by its slowest link; let NCCL build hierarchical, per-card rings and check its measured bus bandwidth against the cards' speed before blaming the model.
- **Reporting throughput without MFU.** Tokens per second cannot be compared across model sizes or clusters; 6·N·tokens/s over the peak FLOPs can, and it is what sets the bill.
- **Editing the global batch without the parallel degrees.** With tensor or pipeline parallelism the data-parallel degree is the world size divided by t·p; a batch computed from the world size changes the recipe or stops the launch.
- **Accumulating gradients without `no_sync`.** Every micro-batch then all-reduces gradients that only matter after the last one.
- **Fully sharding across nodes by reflex.** FSDP over the whole cluster puts every weight gather on the network; hybrid sharding keeps them on NVLink when the state fits in a node's memory.
- **Timing the first steps.** They include compilation, allocator growth and NCCL set-up; skip them, synchronise before reading the clock, and report a median.
- **Long jobs without a checkpoint-and-requeue path.** Time limits, preemptions and failed nodes are routine on a shared cluster; signal the job before the limit, save the full state, and resume.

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
- On a cluster, NVLink inside a node is roughly ten times faster than the network between nodes: hierarchical all-reduce uses every network card at once (about five times faster than a flat ring here), tensor parallelism stays inside a node, pipeline and data parallelism cross the network.
- Training costs about 6·N·T FLOPs; MFU, the achieved share of peak, turns that into days and GPU-hours, and halving MFU doubles the bill.
- Choose a 3D layout by enumerating legal (t, p, d), discarding those that do not fit, and ranking the rest by compute plus bubble plus communication; with pure data parallelism, use the smallest ZeRO stage that fits.
- On Slurm, run one torchrun per node with a c10d rendezvous on the first host, keep the DeepSpeed batch arithmetic consistent with d = world/(t·p), and checkpoint and requeue on a signal before the time limit.
- DDP overlaps a bucketed all-reduce with the backward pass: buckets that are too small pay latency, one huge bucket overlaps nothing. Use `no_sync` for accumulation micro-steps.
- Full sharding minimises memory but moves every gather over the network; hybrid sharding (shard in the node, replicate across nodes) is often the best compromise; ZeRO++ quantises and localises the traffic, and offload trades GPU memory for PCIe time.
- Sequence parallelism splits the activations tensor parallelism leaves whole, at no extra communication; for very long contexts, Ulysses (all-to-all over heads) and ring attention (K/V around a ring) split the sequence itself, with different traffic and limits.
- A synchronous job fails when any GPU does, so its mean time between failures falls with its size; checkpoint about every √(2·C·M), make saves asynchronous and sharded, and shorten restarts.
- Measure strong or weak scaling efficiency after warm-up, look inside the step with a profiler, and test collectives alone before blaming the model.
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
- Narayanan, D., Shoeybi, M., Casper, J., et al. (2021). Efficient large-scale language model training on GPU clusters using Megatron-LM. *SC21*. https://arxiv.org/abs/2104.04473 (3D parallelism and its placement rules).
- Korthikanti, V., Casper, J., Lym, S., et al. (2022). Reducing activation recomputation in large transformer models. https://arxiv.org/abs/2205.05198 (the per-layer activation memory estimate).
- Chowdhery, A., Narang, S., Devlin, J., et al. (2022). PaLM: scaling language modeling with Pathways. https://arxiv.org/abs/2204.02311 (model FLOPs utilisation).
- Rasley, J., Rajbhandari, S., Ruwase, O., He, Y. (2020). DeepSpeed: system optimizations enable training deep learning models with over 100 billion parameters. *KDD 2020*. Configuration reference: https://www.deepspeed.ai/docs/config-json/
- Slurm documentation: `sbatch` (options `--signal`, `--requeue`, `--gpus-per-node`). https://slurm.schedmd.com/sbatch.html
- PyTorch documentation: torchrun (elastic launch and rendezvous). https://pytorch.org/docs/stable/elastic/run.html
- NVIDIA. NCCL documentation and nccl-tests (bus bandwidth). https://github.com/NVIDIA/nccl-tests
- Wang, G., Qin, H., Jacobs, S. A., et al. (2023). ZeRO++: extremely efficient collective communication for giant model training. https://arxiv.org/abs/2306.10209
- Ren, J., Rajbhandari, S., Aminabadi, R. Y., et al. (2021). ZeRO-Offload: democratizing billion-scale model training. *USENIX ATC 2021*. https://arxiv.org/abs/2101.06840
- Rajbhandari, S., Ruwase, O., Rasley, J., Smith, S., He, Y. (2021). ZeRO-Infinity: breaking the GPU memory wall for extreme scale deep learning. *SC21*. https://arxiv.org/abs/2104.07857
- Jacobs, S. A., Tanaka, M., Zhang, C., et al. (2023). DeepSpeed Ulysses: system optimizations for enabling training of extreme long sequence transformer models. https://arxiv.org/abs/2309.14509
- Llama Team, AI @ Meta (2024). The Llama 3 herd of models. https://arxiv.org/abs/2407.21783 (section on infrastructure, reliability and interruptions).
- Young, J. W. (1974). A first order approximation to the optimum checkpoint interval. *Communications of the ACM*, 17(9), 530-531.
- PyTorch documentation: FSDP2 `fully_shard`, distributed checkpoint (`torch.distributed.checkpoint`) and the profiler. https://pytorch.org/docs/stable/distributed.checkpoint.html
- Wu, F. *Distributed AI Systems*. Packt. Chapters 2 (GPU hardware and networking), 3 to 5 (DDP, FSDP, DeepSpeed and Megatron), 8 (running training on Slurm) and 10 (benchmarking); code at https://github.com/PacktPublishing/Distributed-AI-Systems
- Lakshmanan, V., Robinson, S., Munn, M. (2020). *Machine Learning Design Patterns*. O'Reilly. Chapter 4, "Model Training Patterns" (Distribution Strategy).
