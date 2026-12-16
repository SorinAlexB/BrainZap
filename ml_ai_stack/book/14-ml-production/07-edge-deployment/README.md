# 14.7 Edge deployment and ONNX

> Track: **Deep** · Time: ~90 min · Prerequisites: [14.4 GPU programming basics](../04-gpu-programming-basics/README.md), [14.6 Model serving](../06-model-serving/README.md), [8.5 PyTorch essentials](../../08-deep-learning-core/05-pytorch-essentials/README.md)
>
> You will be able to: quantize a model to int8 from scratch and bound its error, run a linear layer in integer arithmetic, compare the result with PyTorch's quantization, prune weights and units and know which kinds of sparsity make a model smaller or faster, export a model to a portable graph that a small runtime can execute, and validate a model file and list the operators a fleet needs.

**Origin.** Running neural networks in integer arithmetic on phones was set out by [Jacob et al. (2018)](#references), whose affine scheme `real = scale × (code − zero_point)` and integer-only inference are the basis of most int8 runtimes. Removing weights from trained networks was studied around 1990 ([LeCun et al. 1990](#references)); the modern recipe of pruning small-magnitude weights and retraining is from [Han et al. (2015)](#references), extended with quantization and coding in Deep Compression ([Han et al. 2016](#references)). Training a small student to imitate a large teacher is knowledge distillation ([Hinton et al. 2015](#references)). ONNX, an open format for model graphs, was started in 2017 by Facebook and Microsoft.

## Why this matters

A model trained on a GPU often has to run somewhere much smaller: a phone, a camera, a microcontroller, a browser, or a server where each request must be cheap. The limits there are memory (the model must fit), memory traffic (reading the weights dominates the time, as in [14.4](../04-gpu-programming-basics/README.md)), energy and, often, the absence of a network connection. Storing each weight in 8 bits instead of 32 makes the file four times smaller and the bytes read per prediction four times fewer; removing whole units makes the arithmetic itself smaller. Both cost accuracy, and you can measure how much. The last step, handing the model to another system without a Python training stack, needs a portable format. This chapter does all three on a small network you can inspect completely.

## Intuition

Three levers shrink a model, and a fourth makes it portable:

| Lever | What changes | Typical effect | Cost |
| --- | --- | --- | --- |
| Quantization | each weight (and activation) stored as a small integer plus a scale | 4x smaller at 8 bits, 8x at 4 bits | rounding error |
| Pruning | some weights or whole units removed | fewer parameters, fewer operations if the sparsity has a structure the hardware can use | accuracy, needs retraining |
| Distillation / smaller architecture | a different, smaller network | fewer FLOPs and bytes | needs training |
| Export to a graph format | the model becomes data: operators plus weights | runs without the training framework | operator coverage |

The picture for quantization: the float values on a number line are replaced by a grid of 256 equally spaced points covering the range of the tensor. Each value snaps to the nearest grid point, so the error is at most half a grid step. A wider range means a coarser grid, which is why one huge outlier can ruin a tensor.

```mermaid
flowchart LR
    T[Trained float32 model] --> Q[Quantize: int8 weights + scales]
    T --> P[Prune: remove weights or units]
    Q --> E[Export graph: operators + weights]
    P --> E
    E --> R[Runtime on the device]
    R --> M[Measure accuracy and latency on the device]
```

## The idea, precisely

### Affine quantization

Choose a scale s > 0 and an integer zero point z, and a code range [q_min, q_max] (for 8 bits: [0, 255] unsigned or [−127, 127] symmetric signed). Quantize and dequantize with

```text
q  = clamp( round(x / s) + z ,  q_min, q_max )
x̂  = s · (q − z)
```

`round` here rounds ties to the nearest even integer, as NumPy and PyTorch do. From a range [x_min, x_max] that includes 0:

```text
asymmetric:  s = (x_max − x_min) / (q_max − q_min),   z = round(q_min − x_min / s)
symmetric:   s = max(|x_min|, |x_max|) / q_max,       z = 0
```

The range is widened to include 0 so that 0.0 is exactly representable: padding and ReLU outputs are exact zeros and must stay that way. Weights are usually symmetric (z = 0, which simplifies the integer arithmetic below); activations after a ReLU are non-negative, so an unsigned asymmetric code uses the range better.

**Error.** For a value inside the range, rounding moves it by at most half a step: |x − x̂| ≤ s/2. If the rounding errors are spread evenly over [−s/2, s/2], their mean square is

```text
MSE = ∫ e² de / s over [−s/2, s/2] = s² / 12
```

With b bits and a fixed range, s halves for each extra bit, so the error power drops by a factor 4, which is 6.02 dB. The signal-to-quantization-noise ratio SQNR = 10·log₁₀(E[x²] / MSE) therefore grows by about 6 dB per bit.

**Clipping trade-off.** A value outside [x_min, x_max] is clipped and its error can be large. If you choose the range from the minimum and maximum of the data, a single outlier makes s large and every other value coarse. Shrinking the range (for example to the central 99.9 percent) makes the step smaller for the bulk at the price of clipping the tails. Which is better depends on the number of bits and on whether the outliers matter to the model: some large language models carry a few activation dimensions with huge values that are important and must not be clipped ([Dettmers et al. 2022](#references)).

**Per-channel scales.** One scale for a whole weight matrix is set by its largest entry. If rows (output channels) have very different magnitudes, small rows are quantized with a step much larger than their values. Giving each row its own scale costs one float per row and removes the problem.

### Integer matrix multiplication

For y = W x + b with activation codes q_x (scale s_x, zero point z_x) and symmetric weight codes q_W (per-row scales s_j), the real-valued output of row j is

```text
y_j = Σ_k  s_j q_W[j,k] · s_x (q_x[k] − z_x)  + b_j
    = s_x s_j · ( Σ_k q_W[j,k] q_x[k]  −  z_x Σ_k q_W[j,k] )  + b_j
```

Everything inside the parentheses is integer arithmetic: the products of 8-bit codes are summed in a 32-bit accumulator, the second term depends only on the weights and can be precomputed, and a single floating-point scale s_x s_j is applied per output element. The accumulator must not overflow: each product is at most 255 × 128 in magnitude, so k terms fit in a signed 32-bit integer when k ≤ ⌊(2³¹ − 1) / (255 · 128)⌋ = 65,793. Real runtimes avoid even that final float multiplication between layers by turning the ratio s_x s_j / s_out into an integer multiplier and a shift ([Jacob et al. 2018](#references); Exercise 4).

### Post-training and quantization-aware training

**Post-training quantization (PTQ)** takes a trained float model, picks ranges (for weights from the tensors, for activations from a few batches of calibration data) and rounds. It is fast and needs no training, and works well at 8 bits. At very low bit widths the rounding error is large enough to change the function. **Quantization-aware training (QAT)** keeps float weights but computes the forward pass with the weights rounded, and passes gradients through the rounding as if it were the identity (the straight-through estimator, [Bengio et al. 2013](#references)): the network learns weights that are good after rounding (surveyed in [Gholami et al. 2021](#references)).

### Pruning, and which sparsity is useful

**Unstructured pruning** removes individual small-magnitude weights, giving a sparse matrix with the same shape. **Structured pruning** removes whole rows, columns, heads or channels, giving a smaller dense matrix. The distinction decides whether you save anything:

- A dense matrix multiplication kernel does the same work whether or not entries are zero. Unstructured sparsity only reduces time with sparse kernels, and those pay off at high sparsity (often 90 percent and more) or with hardware support for specific patterns.
- Sparse storage needs indices. In compressed sparse row (CSR) format, nnz stored values need nnz column indices, so with v-byte values and 4-byte indices the matrix is smaller than the dense one only if the density is below v / (v + 4): below 50 percent for float32, below 20 percent for int8 values.
- Structured pruning makes the matrix dense and small, which every runtime benefits from, but removes whole units and is usually harder on accuracy.

### Latency is not FLOPs

At batch size 1 a fully connected layer reads every weight once and does 2 FLOPs with it, so it is memory-bound ([14.4](../04-gpu-programming-basics/README.md)); its time scales with the bytes of weights. That is why int8 weights speed up such layers about as much as they shrink them, on hardware with fast int8 paths. But the number you care about is the end-to-end time on the target device, which depends on the runtime, the supported operators, the cache sizes and the memory bandwidth. Estimate with bytes and FLOPs; decide by measuring on the device.

## Build it

The code is in [`src/quantize_scratch.py`](src/quantize_scratch.py), [`src/pruning_scratch.py`](src/pruning_scratch.py), [`src/edge_model.py`](src/edge_model.py) (a small digits classifier) and [`src/edge_graph.py`](src/edge_graph.py) (a tiny graph format and runtime).

### Step 1: quantize four numbers by hand

Take x = [−0.5, 0.0, 0.3, 1.0]. Asymmetric 8-bit: s = 1.5/255 = 0.005882, z = round(0 + 0.5/s) = round(85.0) = 85, so 1.0 maps to 170 + 85 = 255 and 0.3 to round(51.0) + 85 = 136. Symmetric 8-bit: s = 1/127 and 0.3 maps to round(38.1) = 38.

```python
import numpy as np
from quantize_scratch import choose_qparams, dequantize, quantize

x = np.array([-0.5, 0.0, 0.3, 1.0])
qa = choose_qparams(-0.5, 1.0, 8, symmetric=False)
print(f"asymmetric: scale={qa.scale:.6f} zero_point={qa.zero_point}")
print("  codes     :", quantize(x, qa).tolist())
print("  dequantized:", np.round(dequantize(quantize(x, qa), qa), 5).tolist())
qs = choose_qparams(-0.5, 1.0, 8, symmetric=True)
print(f"symmetric:  scale={qs.scale:.6f} zero_point={qs.zero_point}")
print("  codes     :", quantize(x, qs).tolist())
print("  dequantized:", np.round(dequantize(quantize(x, qs), qs), 5).tolist())
```

Expected output:

```text
asymmetric: scale=0.005882 zero_point=85
  codes     : [0, 85, 136, 255]
  dequantized: [-0.5, 0.0, 0.3, 1.0]
symmetric:  scale=0.007874 zero_point=0
  codes     : [-64, 0, 38, 127]
  dequantized: [-0.50394, 0.0, 0.29921, 1.0]
```

Zero comes back as exactly 0.0 in both schemes, and 0.3 comes back as 0.3 (asymmetric) and 0.2992 (symmetric), within s/2 of the original.

### Step 2: measure the error and check the theory

```python
from quantize_scratch import error_stats

rng = np.random.default_rng(0)
x = rng.uniform(-1, 1, size=200_000)
print(f"{'bits':>4} {'step s':>10} {'max error':>10} {'s/2':>10} {'MSE':>11} {'s^2/12':>11} {'SQNR dB':>8}")
prev = None
for bits in (4, 5, 6, 7, 8):
    qp = choose_qparams(-1, 1, bits)
    st = error_stats(x, dequantize(quantize(x, qp), qp))
    gain = "" if prev is None else f"  (+{st['sqnr_db'] - prev:.2f})"
    print(f"{bits:>4} {qp.scale:>10.5f} {st['max_abs']:>10.5f} {qp.scale/2:>10.5f} {st['mse']:>11.3e} {qp.scale**2/12:>11.3e} {st['sqnr_db']:>8.2f}{gain}")
    prev = st["sqnr_db"]
```

Expected output:

```text
bits     step s  max error        s/2         MSE      s^2/12  SQNR dB
   4    0.14286    0.07143    0.07143   1.697e-03   1.701e-03    22.92
   5    0.06667    0.03333    0.03333   3.701e-04   3.704e-04    29.53  (+6.61)
   6    0.03226    0.01613    0.01613   8.670e-05   8.672e-05    35.84  (+6.30)
   7    0.01587    0.00794    0.00794   2.092e-05   2.100e-05    42.01  (+6.17)
   8    0.00787    0.00394    0.00394   5.179e-06   5.167e-06    48.07  (+6.06)
```

The maximum error stays just under s/2, the measured MSE matches s²/12, and each extra bit adds close to 6 dB (a little more at low bit widths, because the symmetric signed grid has 2^b − 1 points rather than 2^b).

### Step 3: ranges, outliers and per-channel scales

One outlier among 10,000 well-behaved values. We quantize to 8 bits using the full range, and using the central 99.9 percent of values:

```python
from quantize_scratch import clip_range_percentile, fake_quant

rng = np.random.default_rng(3)
x = rng.normal(size=10_000)
x[0] = 100.0                                   # a single outlier
bulk = slice(1, None)
for name, (lo, hi) in {"min/max range": (x.min(), x.max()),
                       "central 99.9% ": clip_range_percentile(x, 99.9)}.items():
    qp = choose_qparams(lo, hi, 8, symmetric=False)
    xh = dequantize(quantize(x, qp), qp)
    print(f"{name}: step {qp.scale:.4f}  MSE on the 9,999 normal values {error_stats(x[bulk], xh[bulk])['mse']:.2e}  "
          f"error on the outlier {abs(xh[0] - x[0]):.3f}")
```

Expected output:

```text
min/max range: step 0.4065  MSE on the 9,999 normal values 1.38e-02  error on the outlier 0.006
central 99.9% : step 0.0252  MSE on the 9,999 normal values 1.94e-04  error on the outlier 96.677
```

Clipping makes the ordinary values 70 times more accurate and loses the outlier completely (it comes back as 3.3 instead of 100). Whether that is a good trade depends on whether the outlier carries information. The best clipping range also depends on the bit width. For 100,000 standard normal values, the central percentage with the lowest total MSE (clipping error included) is:

```python
rng = np.random.default_rng(0)
g = rng.normal(size=100_000)
print(f"{'bits':>4}  " + "  ".join(f"{p:>7}%" for p in (100, 99.99, 99.9, 99, 95)) + "   best")
for bits in (8, 6, 4):
    row, best = [], (None, 9e9)
    for pct in (100, 99.99, 99.9, 99, 95):
        lo, hi = clip_range_percentile(g, pct)
        qp = choose_qparams(lo, hi, bits, symmetric=False)
        mse = error_stats(g, dequantize(quantize(g, qp), qp))["mse"]
        row.append(f"{mse:8.5f}")
        best = (pct, mse) if mse < best[1] else best
    print(f"{bits:>4}  " + "  ".join(row) + f"   {best[0]}%")
```

Expected output:

```text
bits      100%    99.99%     99.9%       99%       95%   best
   8   0.00011   0.00009   0.00022   0.00197   0.01347   99.99%
   6   0.00178   0.00129   0.00107   0.00251   0.01380   99.9%
   4   0.03148   0.02258   0.01617   0.01202   0.01966   99%
```

At 8 bits the full range is nearly best; at 4 bits it pays to clip to the central 99 percent. Now per-tensor against per-channel scales on a weight matrix whose rows have standard deviations from 0.01 to 2:

```python
rng = np.random.default_rng(4)
W = rng.normal(size=(8, 64)) * np.array([0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0])[:, None]
print("row std      :", np.round(W.std(axis=1), 3).tolist())
for per_channel in (False, True):
    Wh = fake_quant(W, 8, per_channel=per_channel)
    sq = [error_stats(W[i], Wh[i])["sqnr_db"] for i in range(8)]
    print(f"per_channel={per_channel!s:<5} SQNR per row (dB):", np.round(sq, 1).tolist())
```

Expected output:

```text
row std      : [0.01, 0.021, 0.05, 0.097, 0.203, 0.496, 1.026, 1.889]
per_channel=False SQNR per row (dB): [0.4, 5.6, 13.8, 18.9, 25.5, 32.7, 38.9, 44.3]
per_channel=True  SQNR per row (dB): [46.2, 45.6, 43.5, 45.0, 44.4, 42.5, 45.4, 44.3]
```

With a single scale the quietest row has an SQNR of 0.4 dB, which means it is almost pure rounding noise; with per-row scales every row gets 42 to 46 dB.

### Step 4: a linear layer in integer arithmetic

```python
from quantize_scratch import int8_linear, max_safe_inner_dim, quantize_per_channel

rng = np.random.default_rng(5)
x, W, b = rng.normal(size=(4, 64)), rng.normal(size=(10, 64)), rng.normal(size=10)
qx = choose_qparams(x.min(), x.max(), 8, symmetric=False)      # uint8 activations
xq = quantize(x, qx)
Wq, ws = quantize_per_channel(W)                               # int8 weights, one scale per row

y_int = int8_linear(xq, qx, Wq, ws, b)                         # int32 accumulation
y_deq = dequantize(xq, qx) @ (Wq * ws[:, None]).T + b          # float math on the dequantized values
y_float = x @ W.T + b                                          # the original float32 layer
print("integer vs dequantized float matmul, max difference:", f"{np.abs(y_int - y_deq).max():.1e}")
print("integer vs original float layer,     max difference:", f"{np.abs(y_int - y_float).max():.3f}",
      "(typical |y| =", f"{np.abs(y_float).mean():.1f})")
print("largest inner dimension that cannot overflow int32:", max_safe_inner_dim())
```

Expected output:

```text
integer vs dequantized float matmul, max difference: 3.6e-15
integer vs original float layer,     max difference: 0.183 (typical |y| = 5.4)
largest inner dimension that cannot overflow int32: 65793
```

The integer computation reproduces the "dequantize, then multiply in float" result to rounding; what remains is the quantization error of the inputs and weights.

### Step 5: check against PyTorch's quantization

PyTorch has quantized tensor types. Given the same scale and zero point, its integer codes must equal ours exactly. (These functions are marked deprecated in recent PyTorch releases and may be removed, so the check is wrapped to skip gracefully.)

```python
import warnings
import torch

rng = np.random.default_rng(6)
xt = rng.normal(size=1000).astype(np.float32)
qp = choose_qparams(float(xt.min()), float(xt.max()), 8, symmetric=False)
Wt = rng.normal(size=(6, 10)).astype(np.float32)
Wq6, s6 = quantize_per_channel(Wt.astype(np.float64))
try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tq = torch.quantize_per_tensor(torch.tensor(xt), qp.scale, qp.zero_point, torch.quint8)
        tpc = torch.quantize_per_channel(torch.tensor(Wt), torch.tensor(s6), torch.zeros(6, dtype=torch.int64), 0, torch.qint8)
    print("per-tensor uint8 codes identical to torch:", np.array_equal(tq.int_repr().numpy(), quantize(xt, qp)))
    print("per-channel int8 codes identical to torch:", np.array_equal(tpc.int_repr().numpy(), Wq6))
except (AttributeError, RuntimeError) as e:
    print("torch quantized tensors not available here:", type(e).__name__)
```

Expected output:

```text
per-tensor uint8 codes identical to torch: True
per-channel int8 codes identical to torch: True
```

### Step 6: quantize a trained network

A 64-128-64-10 network for scikit-learn's 8x8 digits (17,226 parameters). We train it, then round the weights of all layers to b bits per tensor or per row and measure test accuracy. The test set has 540 images, so one image is 0.19 percentage points; all variants are scored on the same 540 images, so this is a paired comparison and what matters is how many images change their prediction: differences of one or two images (0.2 to 0.4 points) are not meaningful.

```python
from edge_model import accuracy, linear_weights, load_data, make_mlp, train

Xtr, Xte, ytr, yte = load_data()
model = train(make_mlp(), Xtr, ytr, epochs=40)
layers = linear_weights(model)
base = accuracy(layers, Xte, yte)
print(f"float32 accuracy: {base:.4f}  ({sum(W.size + b.size for W, b in layers):,} parameters)")
print(f"{'weight bits':>11} {'per-tensor':>11} {'per-row':>8}")
for bits in (8, 6, 4, 3, 2):
    pt = accuracy([(fake_quant(W, bits), b) for W, b in layers], Xte, yte)
    pc = accuracy([(fake_quant(W, bits, per_channel=True), b) for W, b in layers], Xte, yte)
    print(f"{bits:>11} {pt:>11.4f} {pc:>8.4f}")
```

Expected output:

```text
float32 accuracy: 0.9778  (17,226 parameters)
weight bits  per-tensor  per-row
          8      0.9778   0.9778
          6      0.9759   0.9778
          4      0.9685   0.9722
          3      0.9593   0.9500
          2      0.2611   0.6648
```

Eight and six bits are free, four bits costs about a point, and below that post-training rounding falls apart: with 2 bits each weight takes one of three values {−s, 0, s}. Now let the network adapt. Quantization-aware training starts from the trained weights and trains 10 more epochs with the 2-bit rounding in the forward pass and gradients passed straight through:

```python
import torch
from edge_model import ste_fake_quant

qat = make_mlp()
qat.load_state_dict(model.state_dict())
train(qat, Xtr, ytr, epochs=10, lr=1e-3, weight_transform=ste_fake_quant(2))
qat_layers = linear_weights(qat)
print("2-bit weights, post-training rounding :", f"{accuracy([(fake_quant(W, 2, True), b) for W, b in layers], Xte, yte):.4f}")
print("2-bit weights, quantization-aware     :", f"{accuracy([(fake_quant(W, 2, True), b) for W, b in qat_layers], Xte, yte):.4f}")
```

Expected output:

```text
2-bit weights, post-training rounding : 0.6648
2-bit weights, quantization-aware     : 0.9741
```

QAT turns a collapse into a recovery on this small network. Real networks and real tasks are harder, so expect smaller gains, but the principle holds: let the training see the rounding.

### Step 7: pruning

First unstructured magnitude pruning without retraining: rank all weights of all layers by absolute value and zero the smallest fraction.

```python
from pruning_scratch import (breakeven_density, csr_bytes, dense_bytes, global_magnitude_masks,
                             prune_hidden_units, sparsity)

Ws = [W for W, _ in layers]
print(f"{'sparsity':>8} {'accuracy':>9}")
for sp in (0.0, 0.5, 0.8, 0.9, 0.95):
    masks = global_magnitude_masks(Ws, sp)
    acc = accuracy([(W * m, b) for (W, b), m in zip(layers, masks)], Xte, yte)
    print(f"{sp:>8.2f} {acc:>9.4f}")
```

Expected output:

```text
sparsity  accuracy
    0.00    0.9778
    0.50    0.9741
    0.80    0.9000
    0.90    0.5444
    0.95    0.3778
```

Half the weights can go for free; at 90 percent the network is broken. The standard recipe fine-tunes with the mask held fixed. We prune to 90 percent globally and retrain for 10 epochs, re-applying the mask after every step:

```python
masks90 = global_magnitude_masks(Ws, 0.9)
pruned = make_mlp()
pruned.load_state_dict(model.state_dict())
tmasks = {i: torch.tensor(m, dtype=torch.float32) for i, m in zip((0, 2, 4), masks90)}
with torch.no_grad():
    for i, m in tmasks.items():
        pruned[i].weight.mul_(m)
train(pruned, Xtr, ytr, epochs=10, lr=1e-3, masks=tmasks)
pl = linear_weights(pruned)
nnz = sum(int((W != 0).sum()) for W, _ in pl)
total = sum(W.size for W, _ in pl)
print(f"90% global magnitude pruning + fine-tuning: accuracy {accuracy(pl, Xte, yte):.4f}, "
      f"{nnz:,} of {total:,} weights remain ({nnz / total:.1%})")
print("per-layer sparsity:", [round(sparsity(W), 3) for W, _ in pl])
```

Expected output:

```text
90% global magnitude pruning + fine-tuning: accuracy 0.9481, 1,702 of 17,024 weights remain (10.0%)
per-layer sparsity: [0.888, 0.922, 0.775]
```

Fine-tuning recovers most of the lost accuracy. The ranking is global, so the layers do not lose the same share: the small output layer is pruned least (77.5 percent sparse, against 92 percent for the middle layer), because its weights are larger on average.

Does that sparsity shrink the file? With CSR storage, only below a break-even density:

```python
print("CSR is smaller than dense below density:", {f"{v}-byte values": round(breakeven_density(v), 2) for v in (4, 2, 1)})
rows = [(W.shape[0], W.shape[1], int((W != 0).sum())) for W, _ in pl]
dense32 = sum(dense_bytes(r, c, 4) for r, c, _ in rows)
sparse32 = sum(csr_bytes(r, n, 4) for r, c, n in rows)
sparse8 = sum(csr_bytes(r, n, 1) for r, c, n in rows)
print(f"float32 dense: {dense32:,} B   float32 CSR: {sparse32:,} B   int8 CSR: {sparse8:,} B   int8 dense: {sum(r*c for r, c, _ in rows):,} B")
```

Expected output:

```text
CSR is smaller than dense below density: {'4-byte values': 0.5, '2-byte values': 0.33, '1-byte values': 0.2}
float32 dense: 68,096 B   float32 CSR: 14,436 B   int8 CSR: 9,330 B   int8 dense: 17,024 B
```

At 10 percent density, float32 CSR (14,436 B) is 4.7 times smaller than float32 dense (68,096 B) and a little smaller than int8 dense (17,024 B); int8 CSR is smallest (9,330 B), because 10 percent is below the 20 percent break-even for 1-byte values. Quantization needs no special kernel to realise its savings, while CSR needs a sparse kernel to run fast. (All figures here are weights only, without biases.)

Structured pruning drops whole hidden units, so the result is a smaller dense network. Keep the 64 of 128 first-layer units with the largest incoming-weight norm, build the smaller network, fine-tune briefly:

```python
W1, b1 = layers[0]
W2, b2 = layers[1]
a, bb, c, keep = prune_hidden_units(W1, b1, W2, 0.5)
print("hidden units kept:", len(keep), "of", W1.shape[0])
small = make_mlp((64, len(keep), 64, 10))
with torch.no_grad():
    small[0].weight.copy_(torch.tensor(a)); small[0].bias.copy_(torch.tensor(bb))
    small[2].weight.copy_(torch.tensor(c)); small[2].bias.copy_(torch.tensor(b2))
    small[4].weight.copy_(torch.tensor(layers[2][0])); small[4].bias.copy_(torch.tensor(layers[2][1]))
sl0 = linear_weights(small)
print(f"structured 128 -> {len(keep)}, no retraining: {accuracy(sl0, Xte, yte):.4f}")
train(small, Xtr, ytr, epochs=10, lr=1e-3)
sl = linear_weights(small)
print(f"structured 128 -> {len(keep)}, 10 epochs fine-tuning: {accuracy(sl, Xte, yte):.4f}")
```

Expected output:

```text
hidden units kept: 64 of 128
structured 128 -> 64, no retraining: 0.8611
structured 128 -> 64, 10 epochs fine-tuning: 0.9759
```

### Step 8: the size and cost table

Putting the variants side by side: weight bytes as stored on disk (packed codes plus float32 scales and biases), multiply-accumulates (MACs) per image, and accuracy. For unstructured sparsity the MACs count only non-zero weights and are achievable only with sparse kernels.

```python
def macs(ls):
    return sum(W.shape[0] * W.shape[1] for W, _ in ls)

def macs_nonzero(ls):
    return sum(int((W != 0).sum()) for W, _ in ls)

def quantized_bytes(ls, bits):
    return sum(-(-W.size * bits // 8) + 4 * W.shape[0] + 4 * W.shape[0] for W, _ in ls)

def accq(ls, bits):
    return accuracy([(fake_quant(W, bits, True), b) for W, b in ls], Xte, yte)

n_params_w = sum(W.size for W, _ in layers)
rows = [
    ("float32 dense", 4 * sum(W.size + b.size for W, b in layers), macs(layers), accuracy(layers, Xte, yte)),
    ("int8 per-row", quantized_bytes(layers, 8), macs(layers), accq(layers, 8)),
    ("int4 per-row (PTQ)", quantized_bytes(layers, 4), macs(layers), accq(layers, 4)),
    ("2-bit per-row (QAT)", quantized_bytes(qat_layers, 2), macs(qat_layers), accq(qat_layers, 2)),
    ("90% pruned, float32 CSR", sparse32 + 4 * sum(b.size for _, b in pl), macs_nonzero(pl), accuracy(pl, Xte, yte)),
    ("structured 64 units, float32", 4 * sum(W.size + b.size for W, b in sl), macs(sl), accuracy(sl, Xte, yte)),
    ("structured 64 units + int8", quantized_bytes(sl, 8), macs(sl), accq(sl, 8)),
]
print(f"{'variant':<30} {'bytes':>8} {'vs fp32':>8} {'MACs':>7} {'accuracy':>9}")
for name, nbytes, m, acc in rows:
    print(f"{name:<30} {nbytes:>8,} {rows[0][1] / nbytes:>7.1f}x {m:>7,} {acc:>9.4f}")
```

Expected output:

```text
variant                           bytes  vs fp32    MACs  accuracy
float32 dense                    68,904     1.0x  17,024    0.9778
int8 per-row                     18,640     3.7x  17,024    0.9778
int4 per-row (PTQ)               10,128     6.8x  17,024    0.9722
2-bit per-row (QAT)               5,872    11.7x  17,024    0.9741
90% pruned, float32 CSR          15,244     4.5x   1,702    0.9481
structured 64 units, float32     35,880     1.9x   8,832    0.9759
structured 64 units + int8        9,936     6.9x   8,832    0.9759
```

Read the table the way a deployment engineer would. The int8 and 4-bit rows cut bytes by 3.7 and 6.8 times (not 4 and 8: scales and biases are kept in float32 and are a visible share of a model this small); for a model with millions of weights the overhead disappears. Structured pruning cuts MACs, and combines with quantization. Latency has not been measured anywhere in this table, deliberately: for a model this size the runtime's fixed overhead per call would dominate any timing on this CPU, and a number from a laptop says nothing about a phone. Measure on the device, with the runtime you will ship, and compare against the bytes and MACs estimates.

### Step 9: export to a portable graph

A deployed model is data: a graph of operators plus the weights. Our format in [`src/edge_graph.py`](src/edge_graph.py) has two operators (`Gemm`, `Relu`), and a `QGemm` operator for the quantized version, which holds int8 weights, per-row scales and the calibrated input range. The runtime is `run_graph`, 30 lines of NumPy with no training framework.

```python
from edge_graph import deserialize, export_mlp, quantize_graph, run_graph, serialize, weight_bytes

graph, inits = export_mlp(layers)
qgraph, qinits = quantize_graph(graph, inits, calib_inputs=Xtr)

print("float graph :", [n["op"] for n in graph["nodes"]])
print("int8 graph  :", [n["op"] for n in qgraph["nodes"]])
y_f, y_q = run_graph(graph, inits, Xte), run_graph(qgraph, qinits, Xte)
print(f"accuracy float graph {np.mean(y_f.argmax(1) == yte):.4f}, int8 graph {np.mean(y_q.argmax(1) == yte):.4f}; "
      f"same predicted class on {np.mean(y_f.argmax(1) == y_q.argmax(1)):.1%} of test images")
print(f"weights: {weight_bytes(inits):,} B float32 -> {weight_bytes(qinits):,} B int8 ({weight_bytes(inits) / weight_bytes(qinits):.2f}x)")
f_file, q_file = serialize(graph, inits), serialize(qgraph, qinits)
print(f"serialized files: {len(f_file):,} B -> {len(q_file):,} B ({len(f_file) / len(q_file):.2f}x, includes the graph and array headers)")
g2, i2 = deserialize(q_file)
print("reloaded model gives identical outputs:", np.array_equal(run_graph(g2, i2, Xte), y_q))
```

Expected output:

```text
float graph : ['Gemm', 'Relu', 'Gemm', 'Relu', 'Gemm']
int8 graph  : ['QGemm', 'Relu', 'QGemm', 'Relu', 'QGemm']
accuracy float graph 0.9778, int8 graph 0.9778; same predicted class on 100.0% of test images
weights: 68,904 B float32 -> 18,640 B int8 (3.70x)
serialized files: 70,924 B -> 21,721 B (3.27x, includes the graph and array headers)
reloaded model gives identical outputs: True
```

The reloaded model is a self-contained artifact: an operator list and arrays, executable by any runtime that implements `Gemm`, `Relu` and `QGemm`. That is what ONNX is, with a standardised set of hundreds of operators, a protocol-buffer file format, versioned operator sets ("opsets") so that old models keep their meaning, and optimised runtimes for many chips. PyTorch also has its own exporter, `torch.export`, which captures the model as a graph of ATen operators and works offline:

```python
ep = torch.export.export(model, (torch.randn(3, 64),))
print([str(n.target) for n in ep.graph.nodes if n.op == "call_function"])
```

Expected output:

```text
['aten.linear.default', 'aten.relu.default', 'aten.linear.default', 'aten.relu.default', 'aten.linear.default']
```

### Step 10: inference mode, `torch.compile` and `torch.export`

Three PyTorch tools for serving a model, with code in [`src/compile_export.py`](src/compile_export.py). First, `torch.inference_mode()` is a stricter, slightly faster `torch.no_grad()`: besides not recording a graph, it skips the bookkeeping autograd needs for tensors (version counters, view tracking). The price is that its output tensors can never take part in autograd afterwards.

```python
import logging
from compile_export import BranchlessNet, BreakyNet, exported_ops, graph_report

model.eval()
x = torch.tensor(Xte[:64], dtype=torch.float32)
with torch.no_grad():
    a = model(x)
with torch.inference_mode():
    b = model(x)
print("no_grad      : requires_grad", a.requires_grad, " is_inference", a.is_inference())
print("inference_mode: requires_grad", b.requires_grad, " is_inference", b.is_inference(), " same values:", torch.equal(a, b))
head = torch.nn.Linear(10, 2)
try:
    head(b).sum().backward()
except RuntimeError as err:
    print("backward through an inference tensor:", str(err).split(".")[0])
head(b.clone()).sum().backward()
print("a clone made outside inference mode works with autograd")
```

Expected output:

```text
no_grad      : requires_grad False  is_inference False
inference_mode: requires_grad False  is_inference True  same values: True
backward through an inference tensor: Inference tensors cannot be saved for backward
a clone made outside inference mode works with autograd
```

Second, `torch.compile` traces the Python code into a graph of tensor operations (TorchDynamo) and generates fused kernels for it (TorchInductor); the output must equal eager. Anything the tracer cannot follow, such as `.item()` used in an `if`, is a **graph break**: the graph is cut, Python runs that part, and tracing resumes, which loses most of the benefit. `torch._dynamo.explain` counts them.

```python
compiled = torch.compile(model, backend="aot_eager")        # traces and runs the graph without generating kernels
with torch.inference_mode():
    print("compiled equals eager:", torch.allclose(compiled(x), model(x), atol=1e-6))
z = torch.randn(3, 4)
print("branch with .item()  : graphs, breaks =", graph_report(BreakyNet(), z))
print("branch as torch.where: graphs, breaks =", graph_report(BranchlessNet(), z))
```

Expected output:

```text
compiled equals eager: True
branch with .item()  : graphs, breaks = (2, 1)
branch as torch.where: graphs, breaks = (1, 0)
```

The `mode` argument chooses how much work to spend: `"default"` fuses operations; `"reduce-overhead"` also records CUDA graphs, replaying a whole step with one launch (it helps when kernels are tiny and launch overhead dominates, on a GPU); `"max-autotune"` additionally benchmarks several kernel variants, which can take minutes. Compilation happens at the first call (and again when a shape changes), so a server must warm up before taking traffic. Does it pay off here? The block below does not run in the book because timings depend on the machine; it shows what one run on the CPU used to build this book printed:

```python
# no-run
import time
from compile_export import median_ms

compiled = torch.compile(model)                              # default mode, the Inductor backend
for batch in (1, 256):
    xb = torch.tensor(Xte, dtype=torch.float32).repeat(2, 1)[:batch]
    with torch.inference_mode():
        t0 = time.perf_counter(); compiled(xb); first = time.perf_counter() - t0
        eager, comp = median_ms(lambda: model(xb)), median_ms(lambda: compiled(xb))
    print(f"batch {batch:>3}: eager {eager:.3f} ms, compiled {comp:.3f} ms (speed-up {eager / comp:.2f}x), first compiled call {first:.1f} s")
```

```text
batch   1: eager 0.037 ms, compiled 0.056 ms (speed-up 0.65x), first compiled call 2.1 s
batch 256: eager 0.106 ms, compiled 0.123 ms (speed-up 0.86x), first compiled call 0.9 s
```

For this three-layer network the compiled version is *slower* (speed-up below 1): there are only five operators, each already one fast library call, so fusion has nothing to remove while the compiled wrapper adds its own overhead per call. (The first call took 2 s here because Inductor had cached the kernels from an earlier run; a cold start of the same model took about 30 s.) Compilation pays off for models with many small element-wise operations between the matrix products, such as a Transformer block's layer norms, activations and masks, and above all on GPUs; measure your own model, with warm-up, at the batch sizes you serve.

Third, `torch.export` captures the model ahead of time as an `ExportedProgram`: a graph of ATen operators with the parameters as explicit inputs, no Python left, and shapes that are baked in unless you declare them dynamic. This is PyTorch's own counterpart of the ONNX graph in Step 9, and it is what ExecuTorch and several compilers take as input.

```python
ops, ep = exported_ops(model, x[:8])
print("operators:", ops)
print("parameter inputs:", len(ep.graph_signature.parameters), " matches eager:", torch.allclose(ep.module()(x[:8]), model(x[:8]), atol=1e-6))
try:
    ep.module()(x[:5])
except Exception as err:
    print("a different batch size fails:", str(err).split(":")[0])
ops, ep_dyn = exported_ops(model, x[:8], dynamic_batch=True)
print("with a dynamic batch dimension, batch 5 works:", torch.allclose(ep_dyn.module()(x[:5]), model(x[:5]), atol=1e-6))
```

Expected output:

```text
operators: ['linear', 'relu', 'linear', 'relu', 'linear']
parameter inputs: 6  matches eager: True
a different batch size fails: Guard failed
with a dynamic batch dimension, batch 5 works: True
```

### Step 11: check a model file, and list the operators a fleet needs

A model file is untrusted input to your device: a converter bug, a truncated download or a hand edit can produce a graph that loads and then fails, or worse, runs and returns garbage. `check_graph` in [`src/edge_check.py`](src/edge_check.py) validates a graph and its initializers without running anything, and returns a list of readable problems. It looks for unknown operators, a wrong number of inputs, an input that nothing defines, NaN or infinity in weights, int8 weights that are not int8 in a `QGemm`, and widths that do not line up between consecutive layers. The valid float and quantized graphs from Step 9 should pass; then we damage a copy in five ways, one at a time:

```python
import copy
from edge_check import check_graph, required_ops

print("float graph :", check_graph(graph, inits) or "no problems")
print("int8 graph  :", check_graph(qgraph, qinits) or "no problems")

broken = []
g = copy.deepcopy(graph)
g["nodes"][1]["op"] = "Swish"
broken.append(("operator not in the runtime", g, inits))
i = dict(inits)
del i["W1"]
broken.append(("weights missing from the file", graph, i))
i = dict(inits)
i["W1"] = np.zeros((64, 100), dtype=np.float32)         # should be (64, 128)
broken.append(("wrong width between layers", graph, i))
i = dict(qinits)
i["W0_q"] = qinits["W0_q"].astype(np.float32)           # a QGemm needs int8 weights
broken.append(("QGemm weights stored as float32", qgraph, i))
i = dict(inits)
W = inits["W2"].copy()
W[0, 0] = np.nan
i["W2"] = W
broken.append(("a NaN in a weight", graph, i))
for label, g, i in broken:
    print(f"{label}:")
    for problem in check_graph(g, i):
        print("   ", problem)
```

```text
float graph : no problems
int8 graph  : no problems
operator not in the runtime:
    node 1 (Swish -> a0): unknown operator 'Swish'
weights missing from the file:
    node 2 (Gemm -> h1): input 'W1' is not a graph input, an initializer or an earlier output
wrong width between layers:
    node 2 (Gemm -> h1): weights 'W1' expect 100 inputs but 'a0' has 128
QGemm weights stored as float32:
    node 0 (QGemm -> h0): QGemm weights 'W0_q' have dtype float32, expected int8
a NaN in a weight:
    initializer 'W2' contains NaN or infinity
```

Each fault is named, with the node and tensor that carry it. In a deployment pipeline this check runs after conversion and again on the device before the first inference, since a file can change in transit; it complements, and does not replace, comparing the converted model's outputs with the original ([14.7 Common mistakes](#common-mistakes)). A related question is which operators a device needs. A runtime that implements every operator of a framework is large; devices with little storage ship a **reduced build** that includes only the operators of the models they will run. The list is the union over the fleet's models, which `required_ops` computes:

```python
second_model = {"inputs": ["x"], "outputs": ["y"],
                "nodes": [{"op": "Gemm", "inputs": ["x", "W", "b"], "output": "z"},
                          {"op": "Relu", "inputs": ["z"], "output": "y"}]}
print("float model needs :", required_ops([graph]))
print("int8 model needs  :", required_ops([qgraph]))
print("fleet of all three:", required_ops([graph, qgraph, second_model]))
```

```text
float model needs : ['Gemm', 'Relu']
int8 model needs  : ['QGemm', 'Relu']
fleet of all three: ['Gemm', 'QGemm', 'Relu']
```

ONNX Runtime supports this idea as a "reduced operator" build configured from a list of the models' operators (its documentation describes the tooling; it is not run here). Adding one model to the fleet that uses a new operator changes the list, which is a reason to compute it from the files instead of from memory. The command-line wrapper `python -m mltool check model.bin`, which runs `check_graph` from a shell and sets an exit code for CI, is built in [14.11](../11-command-line-tools-and-packaging/README.md).

## Use it

PyTorch's dynamic quantization stores the weights of `Linear` layers as int8 and quantizes the activations on the fly for each batch. We compare it with the scheme we built. In the PyTorch version used to build this book, a notice says these eager-mode quantization APIs are being migrated to the `torchao` library, so treat the call as the behaviour of this version and check the documentation for yours.

```python
import contextlib
import io

with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    warnings.simplefilter("ignore")
    qmodel = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
with torch.no_grad():
    logits_float = model(torch.tensor(Xte, dtype=torch.float32)).numpy()
    logits_dyn = qmodel(torch.tensor(Xte, dtype=torch.float32)).numpy()
print("dynamically quantized Linear layers:", sum("quantized" in type(m).__module__ for m in qmodel))
print(f"torch dynamic int8: accuracy {np.mean(logits_dyn.argmax(1) == yte):.4f}, "
      f"max logit difference from float {np.abs(logits_dyn - logits_float).max():.3f}")
print(f"our static int8    : accuracy {np.mean(y_q.argmax(1) == yte):.4f}, "
      f"max logit difference from float {np.abs(y_q - y_f).max():.3f}")
```

Expected output:

```text
dynamically quantized Linear layers: 3
torch dynamic int8: accuracy 0.9778, max logit difference from float 0.266
our static int8    : accuracy 0.9778, max logit difference from float 0.179
```

Both land within a fraction of a logit of the float network and keep its accuracy. They differ in how the activation range is chosen (per batch at run time versus calibrated once), which is a real engineering choice: dynamic ranges adapt to the input but cost extra work at run time.

Exporting a model to ONNX and running it with ONNX Runtime, including its own int8 quantization, looks like the following. The `onnx`, `onnxscript` and `onnxruntime` packages are not installed here, so this block is not run, and function names and defaults change between releases (check the current documentation):

```python
# no-run
import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

example = torch.randn(1, 64)
torch.onnx.export(
    model, (example,), "digits.onnx",
    input_names=["x"], output_names=["logits"],
    dynamic_axes={"x": {0: "batch"}, "logits": {0: "batch"}},   # allow any batch size
)

# Optional: dynamic int8 quantization (int8 weights, activations quantized per batch at run time).
quantize_dynamic("digits.onnx", "digits.int8.onnx", weight_type=QuantType.QInt8)

sess = ort.InferenceSession("digits.int8.onnx", providers=["CPUExecutionProvider"])
xs = np.random.rand(5, 64).astype(np.float32)
logits = sess.run(None, {"x": xs})[0]
print(logits.shape)      # (5, 10)

# Always compare against the original model, on the same input, before shipping:
with torch.no_grad():
    ref = model(torch.from_numpy(xs))
print(np.abs(logits - ref.numpy()).max())      # small for int8; check accuracy on real data too
```

After any conversion, check three things on real data: outputs close to the original (and accuracy on a validation set), the supported-operator list of the target runtime, and the latency on the device itself.

**Hardware targets.** The same exported graph runs on very different edge hardware. Phones use Core ML (Apple Neural Engine) or LiteRT, formerly TensorFlow Lite, and ONNX Runtime with NNAPI or QNN on Android. Robots and cameras often use NVIDIA Jetson boards (Orin Nano to AGX Orin), where TensorRT compiles the ONNX graph with INT8 or FP16 kernels for the on-board GPU. Microcontrollers run LiteRT for Microcontrollers in tens of kilobytes. Each runtime supports a different operator set, which is why Step 11 lists the operators a fleet needs before you pick one.

## Common mistakes

- **Judging quantization by the file size alone.** Measure accuracy on held-out data, and on the slices that matter, after quantizing. A 4x smaller model that is wrong on a minority group is not a success ([14.8](../08-monitoring-and-drift/README.md) for monitoring it afterwards).
- **One scale for a whole tensor with outliers.** A single large value sets the step for everything. Use per-channel weight scales, clip activation ranges when the outliers do not matter, and keep sensitive layers (often the first and last) in higher precision.
- **Calibrating on unrepresentative data.** Activation ranges come from the calibration set; if production inputs fall outside it, they are clipped. Use a few hundred real inputs from the deployment distribution.
- **Pruning without retraining, or expecting unstructured sparsity to be faster.** The pruned dense matrix runs at the same speed. Fine-tune with the mask fixed, and verify that your runtime has a sparse kernel for your pattern before counting on speed-ups.
- **Comparing only on a laptop.** FLOPs and file size are estimates. The runtime, supported operators, threading and memory of the target device decide the latency.
- **Shipping a model file nobody checked.** A truncated or hand-edited file can load and still be wrong. Validate the structure (operators, shapes, dtypes, finite weights) in CI and on the device, and compute the operator list for a reduced runtime from the files.
- **Forgetting to re-validate after conversion.** An exporter can silently change an operator's behaviour (for instance padding or rounding). Compare converted outputs with the original on real inputs.

## Summary

- Affine quantization maps floats to integers with `q = clamp(round(x/s) + z)` and back with `x̂ = s(q − z)`; in-range error is at most s/2, MSE is about s²/12, and each extra bit gains about 6 dB of SQNR.
- The range choice is a trade-off: min/max ranges are hurt by outliers, clipped ranges lose the tails, and the best clipping gets tighter as bits fall. Per-channel weight scales protect small-magnitude rows.
- Integer inference sums int8 products in int32 and applies one float scale per output; the zero-point term is folded into a precomputed weight sum. It equals dequantize-then-multiply to rounding.
- PTQ is near-free at 8 bits and degrades below 4; quantization-aware training, which rounds in the forward pass and uses straight-through gradients, can recover most of the loss.
- Unstructured pruning needs fine-tuning and special kernels or formats to pay off (CSR beats dense only below density v/(v+4)); structured pruning shrinks dense matrices and helps every runtime.
- A deployable model is a graph of operators plus weights; ONNX standardises that, and PyTorch's `torch.export` captures the graph. Always re-check accuracy and latency on the target device after conversion.
- `torch.inference_mode` is a stricter `no_grad` whose outputs cannot enter autograd; `torch.compile` traces into a graph and fuses kernels (graph breaks cut it; warm-up and recompilation on new shapes cost time; a small network may run slower); `torch.export` captures an ahead-of-time ATen graph with fixed or declared-dynamic shapes.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Jacob, B., Kligys, S., Chen, B., et al. (2018). Quantization and training of neural networks for efficient integer-arithmetic-only inference. *CVPR 2018*. https://arxiv.org/abs/1712.05877
- LeCun, Y., Denker, J. S., Solla, S. A. (1990). Optimal brain damage. *Advances in Neural Information Processing Systems 2*.
- Han, S., Pool, J., Tran, J., Dally, W. J. (2015). Learning both weights and connections for efficient neural networks. *NeurIPS 2015*. https://arxiv.org/abs/1506.02626
- Han, S., Mao, H., Dally, W. J. (2016). Deep Compression: compressing deep neural networks with pruning, trained quantization and Huffman coding. *ICLR 2016*. https://arxiv.org/abs/1510.00149
- Hinton, G., Vinyals, O., Dean, J. (2015). Distilling the knowledge in a neural network. https://arxiv.org/abs/1503.02531
- Gholami, A., Kim, S., Dong, Z., Yao, Z., Mahoney, M. W., Keutzer, K. (2021). A survey of quantization methods for efficient neural network inference. https://arxiv.org/abs/2103.13630
- Dettmers, T., Lewis, M., Belkada, Y., Zettlemoyer, L. (2022). LLM.int8(): 8-bit matrix multiplication for transformers at scale. *NeurIPS 2022*. https://arxiv.org/abs/2208.07339
- Bengio, Y., Léonard, N., Courville, A. (2013). Estimating or propagating gradients through stochastic neurons for conditional computation (the straight-through estimator). https://arxiv.org/abs/1308.3432
- Gift, N., Deza, A. (2021). *Practical MLOps*, O'Reilly, Chapter 10 (a generic ONNX checker, and "Edge Integration": building a minimal runtime from the list of required operators).
- ONNX project documentation. https://onnx.ai ; ONNX Runtime documentation. https://onnxruntime.ai
- PyTorch documentation. `torch.export` and quantization. https://pytorch.org/docs/stable/
- Gift, N., Deza, A. (2021). *Practical MLOps*, O'Reilly (containers and edge devices; ONNX).
- Treveil, M., et al. (2020). *Introducing MLOps*, O'Reilly.
- Ansel, J., et al. (2024). PyTorch 2: faster machine learning through dynamic Python bytecode transformation and graph compilation. *ASPLOS 2024*. https://pytorch.org/assets/pytorch2-2.pdf
- PyTorch documentation. `torch.export`, `torch.compile` and inference mode. https://pytorch.org/docs/stable/
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 10, "Compiling and Optimizing a PyTorch Model".
