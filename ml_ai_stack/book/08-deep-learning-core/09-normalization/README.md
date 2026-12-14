# 8.9 Batch norm and layer norm

> Track: **Core** · Time: ~75 min · Prerequisites: [8.3 Backpropagation by hand](../03-backpropagation-by-hand/README.md), [8.5 PyTorch essentials](../05-pytorch-essentials/README.md), [8.7 Activations and initialization](../07-activations-and-initialization/README.md)
>
> You will be able to: write the forward and backward pass of batch norm, layer norm and RMSNorm in NumPy and check them against finite differences and PyTorch; explain what changes between training and evaluation for batch norm and why layer norm has no such split; and choose between them for a given architecture.

**Origin.** Batch normalization was introduced by Sergey Ioffe and Christian Szegedy in 2015 ([Ioffe and Szegedy 2015](#references)), who argued that it reduces "internal covariate shift", the drift of each layer's input distribution while earlier layers learn. Layer normalization ([Ba, Kiros and Hinton 2016](#references)) moved the statistics from the batch to the features of one example, which made it usable in recurrent networks and later in Transformers. RMSNorm ([Zhang and Sennrich 2019](#references)) drops the centering. Whether the covariate-shift story is the real reason batch norm works is disputed; [Santurkar et al. (2018)](#references) found evidence that it mainly makes the loss surface smoother.

## Why this matters

[Chapter 8.7](../07-activations-and-initialization/README.md) fixed the scale of the signal at initialization. Nothing keeps it there once training starts: after a few updates the weights change and the activations of a deep network drift again. Normalization layers re-impose a fixed scale at every layer, at every step. The effect is large. In this chapter an 8-layer tanh network that cannot learn at all at learning rate 0.05 trains to 97% test accuracy (mean over 5 seeds) when a batch norm layer is added after each linear layer, and it tolerates a ten times larger learning rate. Every Transformer in [Part 12](../../12-llms/README.md) also contains a normalization layer in every block, so you will meet them again; getting their train/eval behaviour wrong is one of the most common silent bugs in deployed models.

## Intuition

Suppose one neuron's pre-activation z over a mini-batch comes out as 40, 55, 38, 61. The next layer has to cope with whatever scale and offset the previous layers happen to produce today, and tomorrow's weights will change both. Normalization removes that moving target: subtract the mean, divide by the standard deviation, so the values become about -0.87, 0.67, -1.08, 1.28, and then let the network *relearn* the scale and offset it wants through two trainable numbers per neuron, γ (scale) and β (shift).

The two methods differ in what they average over. Take a table of activations with one row per example and one column per feature:

```mermaid
flowchart LR
    A["activations<br/>rows = examples<br/>columns = features"] --> B["batch norm<br/>mean and variance down each column<br/>(across the batch)"]
    A --> C["layer norm<br/>mean and variance along each row<br/>(across the features)"]
```

Batch norm lets examples in a batch influence each other: the output for one example depends on the others. Layer norm treats each row alone. That one difference explains almost everything else, including why batch norm needs running averages at evaluation time and layer norm does not.

## The idea, precisely

### Batch norm, forward

For one feature (one column) with values x₁ … x_m over a mini-batch of m examples:

```text
μ    = (1/m) Σᵢ xᵢ                  batch mean
σ²   = (1/m) Σᵢ (xᵢ − μ)²           batch variance (divide by m, not m − 1)
x̂ᵢ   = (xᵢ − μ) / √(σ² + ε)         normalized value; ε ≈ 10⁻⁵ avoids division by zero
yᵢ   = γ x̂ᵢ + β                     scale and shift, γ and β learned
```

Each feature has its own μ, σ, γ, β. For images, the "feature" is a channel and the average runs over the batch and all spatial positions, so a tensor of shape (N, C, H, W) is normalized with m = N·H·W values per channel.

### Batch norm at evaluation time

At test time you may have one example, or you want the answer not to depend on which other examples happen to be in the batch. So during training the layer also keeps **running averages** of the batch statistics, and evaluation uses those frozen values as constants:

```text
running_mean ← (1 − momentum) · running_mean + momentum · μ
running_var  ← (1 − momentum) · running_var  + momentum · s²
```

with momentum = 0.1 in PyTorch (note: this is the weight of the *new* value, the opposite of the β in optimizer momentum). One detail trips people up: the running variance stores the **unbiased** batch variance s² = (m/(m − 1)) σ², while the normalization during training uses the biased σ². PyTorch does exactly this, and so does the code below.

### Batch norm, backward

Let L be the loss and write dy = ∂L/∂y. The scale and shift are easy:

```text
∂L/∂γ = Σᵢ dyᵢ x̂ᵢ          ∂L/∂β = Σᵢ dyᵢ
```

For the input, define dx̂ᵢ = dyᵢ γ. The trap is that μ and σ² also depend on every xᵢ, so a change in one input moves all m outputs. Using ∂x̂ᵢ/∂xⱼ = (1/σ̃)(δᵢⱼ − 1/m − x̂ᵢ x̂ⱼ/m), where σ̃ = √(σ² + ε) (the three terms come from the numerator, from μ, and from σ²; the last one holds because ∂σ²/∂xⱼ = 2(xⱼ − μ)/m), the chain rule Σᵢ dx̂ᵢ ∂x̂ᵢ/∂xⱼ gives

```text
∂L/∂xⱼ = (1/σ̃) · ( dx̂ⱼ − mean(dx̂) − x̂ⱼ · mean(dx̂ · x̂) )
```

where mean(·) averages over the batch. Read it as: take the upstream gradient, subtract its mean (the gradient component that would only shift all outputs together, which normalization removes), subtract its component along x̂ (which would only rescale them), and divide by σ̃. Two consequences you can test: the input gradients sum to zero over the batch, and adding a constant to all inputs changes nothing.

### Layer norm and RMSNorm

Layer norm applies the same four lines to each example separately, averaging over its D features instead of over the batch:

```text
μ = (1/D) Σⱼ xⱼ      σ² = (1/D) Σⱼ (xⱼ − μ)²      yⱼ = γⱼ (xⱼ − μ)/√(σ² + ε) + βⱼ
```

Here γ and β have one entry per feature, as in batch norm, and the backward formula is the one above with the means taken over the features of one row. Nothing is stored between steps, and training and evaluation behave identically. In a Transformer the "example" is one token's vector, so each token is normalized alone and the result does not depend on the sequence length or batch size.

RMSNorm keeps only the rescaling: yⱼ = γⱼ xⱼ / √(mean(x²) + ε). It skips the mean subtraction and has no β, which saves a little compute and works about as well in language models; its backward pass is dxⱼ = (1/r)(dx̂ⱼ − x̂ⱼ mean(dx̂ · x̂)) with r = √(mean(x²) + ε) (the batch norm formula without the "subtract the mean" term).

### Where it goes and what it replaces

- Put it between the linear (or convolution) layer and the activation, as in the original paper, or after the activation; both are used. Because the mean is subtracted, a bias added right before batch norm has no effect, so layers followed by batch norm are usually built with `bias=False` (you will verify this below).
- Batch norm makes a layer insensitive to the scale of its weights: multiplying W by 10 does not change the output. The effective learning rate of such weights then shrinks as their norm grows, a side effect that interacts with weight decay ([8.10](../10-regularization-for-deep-nets/README.md)).
- Batch norm needs reasonably large batches: with m small the batch statistics are noisy, and with m = 1 the batch variance is 0 and every output collapses to β. Layer norm has no such limit.
- In Transformers, layer norm (or RMSNorm) is applied either after each residual addition ("post-LN", as in the original Transformer) or before each sub-block ("pre-LN"). Pre-LN trains more stably without careful warm-up ([Xiong et al. 2020](#references)), and most recent language models use it; [Part 9](../../09-architectures/README.md) and [Part 12](../../12-llms/README.md) return to this.

The module layout lives in [`src/normalization_scratch.py`](src/normalization_scratch.py).

## Build it

### Step 1: batch norm forward

We write the core for a 2-D input (rows are examples) inline; the module version also handles (N, C, H, W).

```python
import numpy as np
np.set_printoptions(precision=4, suppress=True)

def bn_forward(x, gamma, beta, eps=1e-5):
    mean = x.mean(axis=0)
    var = x.var(axis=0)                       # biased: divides by N
    inv_std = 1.0 / np.sqrt(var + eps)
    xhat = (x - mean) * inv_std
    return gamma * xhat + beta, (xhat, inv_std, gamma)

rng = np.random.default_rng(0)
x = rng.normal(5.0, 3.0, size=(6, 3))
out, _ = bn_forward(x, np.ones(3), np.zeros(3))
print("input mean :", x.mean(axis=0))
print("input std  :", x.std(axis=0))
print("output mean:", out.mean(axis=0))
print("output std :", out.std(axis=0))
```

Output:

```text
input mean : [3.606  4.4465 4.3887]
input std  : [3.4587 1.6107 1.9135]
output mean: [0. 0. 0.]
output std : [1. 1. 1.]
```

### Step 2: batch norm backward, checked against finite differences

We keep the formula derived above and check it numerically. The loss is an arbitrary scalar function of the output (a random weighted sum of squares), so every gradient path is exercised.

```python
import sys
sys.path.insert(0, "src")
from normalization_scratch import numerical_grad, max_rel_error

def bn_backward(dout, cache):
    xhat, inv_std, gamma = cache
    n = xhat.shape[0]
    dgamma = (dout * xhat).sum(axis=0)
    dbeta = dout.sum(axis=0)
    dxhat = dout * gamma
    dx = inv_std / n * (n * dxhat - dxhat.sum(axis=0) - xhat * (dxhat * xhat).sum(axis=0))
    return dx, dgamma, dbeta

x = rng.normal(size=(8, 4)); gamma = rng.normal(1, 0.3, 4); beta = rng.normal(0, 0.3, 4)
w = rng.normal(size=(8, 4))                   # fixed random weights make the loss non-trivial

def loss(x, gamma, beta):
    out, _ = bn_forward(x, gamma, beta)
    return float((w * out ** 2).sum())

out, cache = bn_forward(x, gamma, beta)
dx, dgamma, dbeta = bn_backward(2 * w * out, cache)     # dL/dout = 2 w out
checks = {
    "dx":     (dx,     numerical_grad(lambda a: loss(a, gamma, beta), x)),
    "dgamma": (dgamma, numerical_grad(lambda a: loss(x, a, beta), gamma)),
    "dbeta":  (dbeta,  numerical_grad(lambda a: loss(x, gamma, a), beta)),
}
for name, (analytic, numeric) in checks.items():
    print(f"{name:7s} max relative error = {max_rel_error(analytic, numeric):.1e}")
print("input gradients sum to zero over the batch:", bool(np.allclose(dx.sum(axis=0), 0)))
```

Output:

```text
dx      max relative error = 5.8e-09
dgamma  max relative error = 1.8e-10
dbeta   max relative error = 1.2e-10
input gradients sum to zero over the batch: True
```

Errors of about 10⁻⁸ or smaller mean the formula is right (finite differences with step 10⁻⁶ cannot do better than that). If you drop the `- xhat * (...)` term, `dx` error jumps to about 10⁻¹, a quick way to see that the σ² dependence matters.

### Step 3: running statistics and evaluation mode

`BatchNorm` in the module wraps the forward and backward functions, keeps the running averages, and switches behaviour with a `training` flag. Feed it 100 batches from a distribution with mean 5 and variance 9:

```python
from normalization_scratch import BatchNorm

bn = BatchNorm(3)
for step in range(100):
    bn.forward(rng.normal(5.0, 3.0, size=(32, 3)))
print("running mean:", bn.running_mean)
print("running var :", bn.running_var)

bn.training = False                           # evaluation mode: use the running statistics
one = rng.normal(5.0, 3.0, size=(1, 3))
print("eval on a single example:", bn.forward(one))
```

Output:

```text
running mean: [5.0769 5.035  5.115 ]
running var : [9.0832 9.017  8.187 ]
eval on a single example: [[-1.1495  1.1647  0.6291]]
```

The running averages land near 5 and 9, the true mean and variance, and a single example can now be normalized. In training mode the same call would raise an error: with one value the batch variance is 0, so every output would be β, and the unbiased running variance would divide by zero.

### Step 4: layer norm, forward and backward

The formulas are the batch norm ones with the axis changed from the batch to the features.

```python
from normalization_scratch import layernorm_forward, layernorm_backward

x = rng.normal(size=(5, 6)); gamma = rng.normal(1, 0.3, 6); beta = rng.normal(0, 0.3, 6)
w = rng.normal(size=(5, 6))

def ln_loss(x, gamma, beta):
    out, _ = layernorm_forward(x, gamma, beta)
    return float((w * out ** 2).sum())

out, cache = layernorm_forward(x, gamma, beta)
dx, dgamma, dbeta = layernorm_backward(2 * w * out, cache)
for name, analytic, numeric in [
        ("dx", dx, numerical_grad(lambda a: ln_loss(a, gamma, beta), x)),
        ("dgamma", dgamma, numerical_grad(lambda a: ln_loss(x, a, beta), gamma)),
        ("dbeta", dbeta, numerical_grad(lambda a: ln_loss(x, gamma, a), beta))]:
    print(f"{name:7s} max relative error = {max_rel_error(analytic, numeric):.1e}")
normalized, _ = layernorm_forward(x, np.ones(6), np.zeros(6))
print("each row has mean 0:", bool(np.allclose(normalized.mean(axis=1), 0)))
print("each row has variance 1:", np.round(normalized.var(axis=1), 4))
```

Output:

```text
dx      max relative error = 9.4e-08
dgamma  max relative error = 4.7e-10
dbeta   max relative error = 5.8e-10
each row has mean 0: True
each row has variance 1: [1.     1.     1.     0.9999 1.    ]
```

### Step 5: RMSNorm and the 4-D case

```python
from normalization_scratch import (rmsnorm_forward, rmsnorm_backward,
                                   batchnorm_forward, batchnorm_backward)

x = rng.normal(size=(4, 6)); gamma = rng.normal(1, 0.3, 6); w = rng.normal(size=(4, 6))
def rms_loss(x, gamma):
    return float((w * rmsnorm_forward(x, gamma)[0] ** 2).sum())
out, cache = rmsnorm_forward(x, gamma)
dx, dgamma = rmsnorm_backward(2 * w * out, cache)
print("RMSNorm dx     error:", f"{max_rel_error(dx, numerical_grad(lambda a: rms_loss(a, gamma), x)):.1e}")
print("RMSNorm dgamma error:", f"{max_rel_error(dgamma, numerical_grad(lambda a: rms_loss(x, a), gamma)):.1e}")
print("mean square of each normalized row:", (rmsnorm_forward(x, np.ones(6))[0] ** 2).mean(axis=1))

x4 = rng.normal(size=(2, 3, 4, 4)); g = rng.normal(1, 0.3, 3); b = rng.normal(size=3)
w4 = rng.normal(size=x4.shape)
def loss4(x):
    return float((w4 * batchnorm_forward(x, g, b)[0] ** 2).sum())
out, cache = batchnorm_forward(x4, g, b)
dx, _, _ = batchnorm_backward(2 * w4 * out, cache)
print("(N, C, H, W) batch norm dx error:", f"{max_rel_error(dx, numerical_grad(loss4, x4)):.1e}")
```

Output:

```text
RMSNorm dx     error: 2.4e-08
RMSNorm dgamma error: 2.4e-09
mean square of each normalized row: [1. 1. 1. 1.]
(N, C, H, W) batch norm dx error: 3.1e-08
```

### Step 6: who depends on whom

Take one example and put it into two different batches. Batch norm gives it different outputs; layer norm does not.

```python
batch_a = rng.normal(size=(8, 4))
batch_b = batch_a.copy(); batch_b[1:] = rng.normal(size=(7, 4))     # same first row, new batch-mates
ones, zeros = np.ones(4), np.zeros(4)
print("example 0 under batch norm, batch A:", bn_forward(batch_a, ones, zeros)[0][0])
print("example 0 under batch norm, batch B:", bn_forward(batch_b, ones, zeros)[0][0])
print("example 0 under layer norm, batch A:", layernorm_forward(batch_a, ones, zeros)[0][0])
print("example 0 under layer norm, batch B:", layernorm_forward(batch_b, ones, zeros)[0][0])
```

Output:

```text
example 0 under batch norm, batch A: [ 0.8249 -1.101   0.8732  0.9778]
example 0 under batch norm, batch B: [ 1.2759 -0.9806  0.8844  1.6913]
example 0 under layer norm, batch A: [ 0.5059 -1.6228  0.0651  1.0518]
example 0 under layer norm, batch B: [ 0.5059 -1.6228  0.0651  1.0518]
```

How noisy is that dependence? Fix one input and put it in 2,000 random batches of size m, with the other rows drawn from the same distribution. The standard deviation of its normalized value, averaged over four features, measures the noise batch norm adds:

```python
x0 = np.array([1.0, -0.5, 0.3, 2.0])
for m in [2, 8, 32, 128]:
    vals = []
    for _ in range(2000):
        batch = np.vstack([x0, rng.normal(size=(m - 1, 4))])
        vals.append(bn_forward(batch, ones, zeros)[0][0])
    print(f"batch size {m:>3}: std of the normalized value = {np.std(vals, axis=0).mean():.3f}")
```

Output:

```text
batch size   2: std of the normalized value = 0.726
batch size   8: std of the normalized value = 0.402
batch size  32: std of the normalized value = 0.215
batch size 128: std of the normalized value = 0.113
```

At m = 2 the normalized value of each feature is always ±1 (the two values are x̂ = ±1 whatever they are), so the noise is large and the information is gone; the noise falls roughly like 1/√m. This is why batch norm is avoided for tiny batches, and why some noise at moderate sizes is sometimes credited with a mild regularizing effect.

## Use it

### Match PyTorch layer by layer

Everything in float64 so differences are rounding errors. We first pin PyTorch to one CPU thread: floating-point sums are added in an order that depends on the thread count, so the last digits of the printed rounding errors (and, in the training run below, the whole trajectory) would otherwise differ from machine to machine. We compare the forward output, the gradients of the input, γ and β, the running statistics after one training batch, and the evaluation-mode output.

```python
import torch, torch.nn as nn
torch.set_num_threads(1)          # float32 and float64 sums depend on the thread count
from normalization_scratch import (BatchNorm, layernorm_forward, layernorm_backward,
                                   rmsnorm_forward, rmsnorm_backward)

def tt(a, grad=False):
    return torch.tensor(a, dtype=torch.float64, requires_grad=grad)

def report(name, ours, theirs):
    print(f"{name:30s} max |ours - torch| = {np.max(np.abs(ours - theirs.detach().numpy())):.1e}")

x = rng.normal(2.0, 3.0, size=(16, 5)); gamma = rng.normal(1, 0.3, 5); beta = rng.normal(0, 0.3, 5)
dout = rng.normal(size=(16, 5))

tx, tm = tt(x, True), nn.BatchNorm1d(5, dtype=torch.float64)
with torch.no_grad():
    tm.weight.copy_(tt(gamma)); tm.bias.copy_(tt(beta))
tout = tm(tx); tout.backward(tt(dout))

ours = BatchNorm(5); ours.gamma, ours.beta = gamma.copy(), beta.copy()
out = ours.forward(x); dx, dgamma, dbeta = ours.backward(dout)
report("BatchNorm1d forward", out, tout)
report("BatchNorm1d dx", dx, tx.grad)
report("BatchNorm1d dgamma", dgamma, tm.weight.grad)
report("BatchNorm1d dbeta", dbeta, tm.bias.grad)
report("running mean after 1 batch", ours.running_mean, tm.running_mean)
report("running var after 1 batch", ours.running_var, tm.running_var)

tm.eval(); ours.training = False
x_new = rng.normal(2.0, 3.0, size=(3, 5))
report("eval-mode forward", ours.forward(x_new), tm(tt(x_new)))

xs = rng.normal(size=(7, 10)); g = rng.normal(1, 0.3, 10); b = rng.normal(size=10); ds = rng.normal(size=xs.shape)
tl, ml = tt(xs, True), nn.LayerNorm(10, dtype=torch.float64)
with torch.no_grad():
    ml.weight.copy_(tt(g)); ml.bias.copy_(tt(b))
ml(tl).backward(tt(ds))
out, cache = layernorm_forward(xs, g, b); dx, dg, db = layernorm_backward(ds, cache)
report("LayerNorm forward", out, ml(tt(xs)))
report("LayerNorm dx", dx, tl.grad)
report("LayerNorm dgamma", dg, ml.weight.grad)

tr, mr = tt(xs, True), nn.RMSNorm(10, eps=1e-6, dtype=torch.float64)
with torch.no_grad():
    mr.weight.copy_(tt(g))
mr(tr).backward(tt(ds))
out, cache = rmsnorm_forward(xs, g, 1e-6); dx, dg = rmsnorm_backward(ds, cache)
report("RMSNorm forward", out, mr(tt(xs)))
report("RMSNorm dx", dx, tr.grad)
report("RMSNorm dgamma", dg, mr.weight.grad)
```

Output:

```text
BatchNorm1d forward            max |ours - torch| = 4.4e-16
BatchNorm1d dx                 max |ours - torch| = 1.1e-16
BatchNorm1d dgamma             max |ours - torch| = 3.6e-15
BatchNorm1d dbeta              max |ours - torch| = 0.0e+00
running mean after 1 batch     max |ours - torch| = 0.0e+00
running var after 1 batch      max |ours - torch| = 2.2e-16
eval-mode forward              max |ours - torch| = 8.9e-16
LayerNorm forward              max |ours - torch| = 2.2e-16
LayerNorm dx                   max |ours - torch| = 6.7e-16
LayerNorm dgamma               max |ours - torch| = 1.3e-15
RMSNorm forward                max |ours - torch| = 0.0e+00
RMSNorm dx                     max |ours - torch| = 4.4e-16
RMSNorm dgamma                 max |ours - torch| = 4.4e-16
```

All agree to rounding error, including the running variance, which confirms the unbiased-variance convention. A bias before batch norm really is redundant:

```python
W = rng.normal(size=(5, 4)); h = rng.normal(size=(32, 5)); b1 = rng.normal(size=4)
without, _ = batchnorm_forward(h @ W, np.ones(4), np.zeros(4))
with_bias, _ = batchnorm_forward(h @ W + b1, np.ones(4), np.zeros(4))
print("max difference with and without a bias before batch norm:", f"{np.abs(without - with_bias).max():.1e}")
```

Output:

```text
max difference with and without a bias before batch norm: 4.4e-16
```

### What it buys: an 8-layer network

The same experiment as in [8.7](../07-activations-and-initialization/README.md) in spirit: a deep, narrow tanh network (8 hidden layers of 32 units, PyTorch's default initialization) on the 8×8 digits data, trained with plain SGD for 20 epochs, with no normalization, batch norm, or layer norm after every linear layer. A single run of such a network is chaotic (a different shuffling order or summation order can move the final loss a lot), so each cell below is the mean over 5 seeds, with the lowest and highest test accuracy next to it. Evaluation uses `net.eval()`, so batch norm runs on its running statistics.

```python
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

X, y = load_digits(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X / 16.0, y, test_size=0.3, random_state=0, stratify=y)
Xtr, Xte = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(Xte, dtype=torch.float32)
ytr, yte = torch.tensor(ytr), torch.tensor(yte)

def make_net(norm, seed, depth=8, width=32):
    torch.manual_seed(seed)
    layers, d = [], 64
    for _ in range(depth):
        layers.append(nn.Linear(d, width))
        if norm == "batch":
            layers.append(nn.BatchNorm1d(width))
        if norm == "layer":
            layers.append(nn.LayerNorm(width))
        layers.append(nn.Tanh())
        d = width
    layers.append(nn.Linear(d, 10))
    return nn.Sequential(*layers)

def train(norm, lr, seed, epochs=20, batch=64):
    net = make_net(norm, seed)
    opt = torch.optim.SGD(net.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        net.train()
        for idx in torch.randperm(len(Xtr), generator=gen).split(batch):
            if len(idx) < 2:
                continue
            opt.zero_grad()
            F.cross_entropy(net(Xtr[idx]), ytr[idx]).backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        return F.cross_entropy(net(Xtr), ytr).item(), (net(Xte).argmax(1) == yte).float().mean().item()

seeds = range(5)
print(f"{'norm':>6} {'lr':>5} {'train loss':>11} {'test acc':>9} {'min acc':>8} {'max acc':>8}")
for norm in ["none", "batch", "layer"]:
    for lr in [0.05, 0.5]:
        res = np.array([train(norm, lr, seed) for seed in seeds])      # one row per seed
        print(f"{norm:>6} {lr:>5} {res[:, 0].mean():>11.3f} {res[:, 1].mean():>9.3f} {res[:, 1].min():>8.3f} {res[:, 1].max():>8.3f}")
```

Output:

```text
  norm    lr  train loss  test acc  min acc  max acc
  none  0.05       2.299     0.175    0.102    0.263
  none   0.5       0.884     0.647    0.576    0.713
 batch  0.05       0.041     0.969    0.961    0.976
 batch   0.5       0.226     0.925    0.807    0.978
 layer  0.05       0.072     0.965    0.948    0.974
 layer   0.5       0.661     0.719    0.513    0.852
```

Without normalization at learning rate 0.05 the loss stays at ln 10 = 2.30 (chance level: 17% mean test accuracy over 5 seeds), and even at 0.5 it reaches only 65% on average. With batch norm the same network trains at both rates: 97% at 0.05 and 92% on average at 0.5, a learning rate ten times larger, though one of the five seeds at 0.5 stays at 81%. Layer norm matches batch norm at 0.05 (96.5% against 96.9%, a difference far smaller than the spread between seeds), so this experiment does not rank the two there. At 0.5 layer norm does clearly worse here (72% on average, 51% to 85%), so in this experiment only batch norm tolerates the ten times larger rate. On plain MLPs and CNNs batch norm usually wins when batches are large, and layer norm earns its place where batch statistics are unavailable or unreliable (sequences, small batches, autoregressive generation). This is one small experiment on one dataset with five seeds: treat it as a demonstration of the effect, not a ranking.

## Common mistakes

- **Forgetting `model.eval()`.** In training mode batch norm normalizes with the statistics of the current batch and keeps updating the running averages. An evaluation done in training mode gives answers that depend on the batch (and on its size) and silently corrupts the running statistics. The mirror image is also common: calling `eval()` for a validation pass and never calling `train()` again.
- **Batch norm with tiny or non-representative batches.** With m of 2 to 8 the statistics are noise (Step 6). Also beware of a final batch of size 1, which raises an error in training mode, and of a validation set sorted by class, whose batches do not look like the data.
- **Normalizing over the wrong axis.** Batch norm averages over the batch (and spatial) axes, layer norm over the features. Calling `LayerNorm` with the wrong `normalized_shape`, or putting channels last and using the (N, C) convention, normalizes something else without any error message.
- **A bias, or weight decay on γ and β.** The bias before batch norm is wasted parameters; and decaying γ and β pulls the learned scale towards zero. A common practice is to exempt norm parameters and biases from weight decay ([8.10](../10-regularization-for-deep-nets/README.md)).
- **Fine-tuning with frozen weights but live statistics.** Setting `requires_grad=False` on a pretrained network does not stop batch norm layers from updating their running averages in `train()` mode. Put those layers in `eval()` mode too, if you want them fixed.

## Summary

- Batch norm normalizes each feature over the batch (and spatial positions), then applies a learned scale γ and shift β; layer norm normalizes each example over its features; RMSNorm only rescales by the root mean square.
- The backward pass of all three is dx = (1/σ̃)(dx̂ − mean(dx̂) − x̂ · mean(dx̂ · x̂)) (RMSNorm without the second term), with the means over the normalized axis; check it with finite differences.
- Batch norm has two modes: batch statistics in training, running averages in evaluation (momentum 0.1, unbiased variance for the running estimate). Layer norm has one.
- Batch norm couples the examples in a batch and needs large enough batches; layer norm does not, which is why Transformers use it (or RMSNorm).
- A bias before batch norm is redundant, and normalization makes a layer invariant to the scale of its weights.
- With normalization an 8-layer network that did not train at all in this chapter's experiment trained well with batch norm (and with layer norm at the smaller rate), and batch norm tolerated a ten times larger learning rate. Averaged over seeds, the batch-versus-layer difference at the small rate is within noise.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Ioffe, S. and Szegedy, C. (2015). Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift. ICML. arXiv:1502.03167. https://arxiv.org/abs/1502.03167
- Ba, J. L., Kiros, J. R. and Hinton, G. E. (2016). Layer Normalization. arXiv:1607.06450. https://arxiv.org/abs/1607.06450
- Zhang, B. and Sennrich, R. (2019). Root Mean Square Layer Normalization. NeurIPS. arXiv:1910.07467. https://arxiv.org/abs/1910.07467
- Santurkar, S., Tsipras, D., Ilyas, A. and Madry, A. (2018). How Does Batch Normalization Help Optimization? NeurIPS. arXiv:1805.11604. https://arxiv.org/abs/1805.11604
- Xiong, R. et al. (2020). On Layer Normalization in the Transformer Architecture. ICML. arXiv:2002.04745. https://arxiv.org/abs/2002.04745
- Géron, A. (2025). Hands-On Machine Learning with Scikit-Learn and PyTorch. O'Reilly. Chapter 11, "Training Deep Neural Networks".
