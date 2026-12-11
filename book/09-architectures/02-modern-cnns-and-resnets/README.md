# 9.2 Modern CNNs and residual networks

> Track: **Core** · Time: ~70 min · Prerequisites: [9.1 Convolutional neural networks](../01-convolutional-networks/README.md), [8.9 Batch norm and layer norm](../../08-deep-learning-core/09-normalization/README.md), [8.8 Optimizers](../../08-deep-learning-core/08-optimizers/README.md)
>
> You will be able to: explain the design ideas from AlexNet to ResNet with parameter arithmetic, build a residual block that matches a NumPy re-derivation to 1e-10, rebuild ResNet-18 to its exact published parameter count, and show on real data that deep plain networks train worse than residual ones.

**Origin.** Residual networks were introduced by He, Zhang, Ren and Sun at Microsoft Research in December 2015 and published at CVPR 2016 ([He et al. 2016](#references)); an ensemble of them won the ILSVRC 2015 ImageNet classification task with 3.57% top-5 error, using networks of up to 152 layers. They built on a line of ImageNet winners that started with AlexNet ([Krizhevsky et al. 2012](#references)).

## Why this matters

Until 2015, simply stacking more layers on a CNN eventually made it worse, and not because of overfitting: the *training* error went up. He et al. showed a 56-layer plain network with higher training error on CIFAR-10 than a 20-layer one. That is strange, since the deeper network could in principle copy the shallow one and make its extra layers compute the identity. The optimizer just could not find that solution. A one-line change, adding the input of a block to its output, removed the problem, and residual connections are now in almost every deep architecture: every Transformer block ([9.5](../05-transformer-from-scratch/README.md)) has two of them.

## Intuition

A handful of ideas carried CNNs from LeNet's 60,000 parameters to networks with hundreds of layers.

| Model (year) | Depth | Idea that stuck |
| --- | --- | --- |
| LeNet-5 (1998) | 7 layers | conv, pool, conv, pool, dense: the template from [9.1](../01-convolutional-networks/README.md) |
| AlexNet (2012) | 8 layers, 60 M parameters | ReLU instead of tanh, dropout, data augmentation, training on two GPUs |
| VGG (2014) | 16 to 19 layers | only 3×3 convolutions, stacked; depth matters |
| GoogLeNet / Inception (2014) | 22 layers | parallel branches, cheap 1×1 convolutions to shrink channels |
| ResNet (2015) | up to 152 layers | identity shortcut around every pair of layers |

AlexNet's ILSVRC-2012 entry reached 15.3% top-5 test error against 26.2% for the next-best entry, the moment the field switched to deep learning for vision ([Krizhevsky et al. 2012](#references)).

**Small kernels, stacked.** Two 3×3 layers see a 5×5 patch (receptive field 1 + 2 + 2 = 5), with 2·9·C² = 18C² weights instead of 25C² for one 5×5 layer, and with an extra ReLU in between. Three 3×3 layers see 7×7 for 27C² instead of 49C². VGG used this everywhere ([Simonyan & Zisserman 2015](#references)).

**1×1 convolutions.** A 1×1 kernel looks at one pixel, so it is a dense layer applied to the C-vector of channels at every position, shared across positions. It mixes channels and can shrink them cheaply: 256 → 64 channels costs 256·64 weights. This came from Network in Network ([Lin et al. 2014](#references)), as did global average pooling, and Inception used it to keep 22 layers affordable ([Szegedy et al. 2015](#references)).

**Residual connections.** Instead of asking a block to learn the mapping H(x) it should compute, let it learn the *change* F(x) = H(x) − x and output x + F(x). If the best thing for a block to do is nothing, it only has to drive its weights towards zero, which is easy, instead of learning an exact identity through two convolutions and ReLUs, which is hard.

```mermaid
flowchart LR
    X["x"] --> C1["conv 3×3<br/>BN, ReLU"] --> C2["conv 3×3<br/>BN"] --> ADD(("+"))
    X -- "identity (or 1×1 conv if the shape changes)" --> ADD
    ADD --> R["ReLU"] --> Y["output"]
```

## The idea, precisely

**Residual block.** With x the input and F a small stack of layers with weights W,

```text
y = σ( F(x; W) + S(x) )
```

where σ is ReLU and S is the shortcut. S is the identity when F keeps the shape. When F changes the number of channels or uses stride 2, S is a 1×1 convolution with that stride (plus batch norm), called a **projection shortcut**. In the **basic block** (ResNet-18 and 34), F is conv3×3 → BN → ReLU → conv3×3 → BN. In the **bottleneck block** (ResNet-50 and deeper), F is 1×1 (shrink channels by 4) → 3×3 → 1×1 (expand back), which is much cheaper at high channel counts.

**Why gradients flow.** Take the simplified form without the final ReLU, x_{l+1} = x_l + F_l(x_l), as in the "pre-activation" ResNet ([He et al. 2016b](#references)). Unrolling from block l to a later block L,

```text
x_L = x_l + Σ_{i=l}^{L-1} F_i(x_i)

∂loss/∂x_l = ∂loss/∂x_L · ( I + ∂/∂x_l Σ_{i=l}^{L-1} F_i(x_i) )
```

The identity term I carries the gradient from the top to any block directly, whatever the F terms do. In a plain network the gradient is instead a product of L − l Jacobians, which can shrink or blow up exponentially with depth. Exercise 5 measures exactly this.

**Global average pooling.** After the last block, average each channel over all positions: a C×H×W tensor becomes a C-vector, followed by one linear layer. There are no position-specific weights, so the head does not grow with the image size and the network is far less sensitive to where an object is. ResNet-18 has 11.7 million parameters, while VGG-16, which flattens a 512×7×7 map into dense layers of 4,096 units, has about 138 million.

**Zero-initialized residuals.** Setting the scale γ of the last batch norm in each block to 0 at the start makes every block output σ(x) = x for non-negative x, so the whole network starts as a shallow one and grows into its depth ([Goyal et al. 2017](#references)).

## Build it

The code is in [`src/resnet_blocks.py`](src/resnet_blocks.py).

### Step 1: parameter arithmetic, checked

Training results on a CPU can change slightly with the number of threads, because the order of floating-point additions changes. The first line below fixes one thread so that your numbers match the ones printed here.

```python
import torch
from torch import nn

torch.set_num_threads(1)   # same thread count everywhere, so the printed numbers reproduce

def weights(m):
    return sum(p.numel() for p in m.parameters())

C = 64
print("one 5x5        :", weights(nn.Conv2d(C, C, 5, bias=False)))
print("two 3x3        :", weights(nn.Sequential(nn.Conv2d(C, C, 3, bias=False), nn.Conv2d(C, C, 3, bias=False))))
print("full 3x3, 64->128      :", weights(nn.Conv2d(64, 128, 3, bias=False)))
print("depthwise + pointwise  :", weights(nn.Sequential(nn.Conv2d(64, 64, 3, groups=64, bias=False),
                                                        nn.Conv2d(64, 128, 1, bias=False))))
```

```text
one 5x5        : 102400
two 3x3        : 73728
full 3x3, 64->128      : 73728
depthwise + pointwise  : 8768
```

25·64² = 102,400 against 18·64² = 73,728. The last line is the **depthwise-separable** convolution of MobileNet ([Howard et al. 2017](#references)): one 3×3 filter per channel (`groups=64`), then a 1×1 layer to mix channels, for about an eighth of the weights.

A 1×1 convolution really is a per-pixel linear layer:

```python
torch.manual_seed(0)
x = torch.randn(2, 64, 5, 5)
conv1x1 = nn.Conv2d(64, 16, 1, bias=False)
as_linear = torch.einsum("oc,nchw->nohw", conv1x1.weight[:, :, 0, 0], x)
print("1x1 conv == per-pixel matrix multiply:", torch.allclose(conv1x1(x), as_linear, atol=1e-6))
```

```text
1x1 conv == per-pixel matrix multiply: True
```

### Step 2: a residual block

`BasicBlock(c_in, c_out, stride)` is the module in the diagram. With `residual=False` it drops the shortcut, giving the matching plain block with exactly the same layers and parameters, so the two can be compared fairly.

```python
from resnet_blocks import BasicBlock

x = torch.randn(4, 16, 8, 8)
same = BasicBlock(16, 16)
down = BasicBlock(16, 32, stride=2)
print("identity shortcut  :", tuple(same(x).shape), type(same.shortcut).__name__)
print("projection shortcut:", tuple(down(x).shape), [type(m).__name__ for m in down.shortcut])
```

```text
identity shortcut  : (4, 16, 8, 8) Identity
projection shortcut: (4, 32, 4, 4) ['Conv2d', 'BatchNorm2d']
```

### Step 3: check the math in NumPy

Modules hide details: which operations run, in what order, and what batch norm does at inference. `basic_block_numpy` recomputes the block in eval mode from the formulas alone (cross-correlation, BN as γ(x − μ)/√(σ² + ε) + β with the running statistics, ReLU, add) and we compare.

```python
from resnet_blocks import basic_block_numpy

torch.manual_seed(1)
block = BasicBlock(8, 16, stride=2).double()
block.train()
for _ in range(5):                       # a few forward passes give the BN layers real running statistics
    block(torch.randn(32, 8, 9, 9, dtype=torch.float64))
block.eval()
x = torch.randn(3, 8, 9, 9, dtype=torch.float64)
with torch.no_grad():
    ref = block(x).numpy()
diff = abs(basic_block_numpy(x.numpy(), block) - ref).max()
print("output", ref.shape, "max difference below 1e-10:", diff < 1e-10)
```

```text
output (3, 16, 5, 5) max difference below 1e-10: True
```

### Step 4: a zero-initialized block starts as the identity

```python
torch.manual_seed(0)
blk = BasicBlock(16, 16, zero_init=True).eval()
x = torch.rand(2, 16, 8, 8)              # non-negative, like the output of a previous ReLU
print("block(x) == x:", torch.equal(blk(x), x))
```

```text
block(x) == x: True
```

### Step 5: plain versus residual, as depth grows

Now the experiment from the paper, at toy scale. `DigitsResNet(n_blocks, residual)` is a stem convolution, `n_blocks` blocks of 16 channels on the 8×8 digits, global average pooling and a linear layer. Each block has two conv layers, so 16 blocks means 33 conv layers. We train plain and residual versions of the same depth with Adam for 10 epochs and compare the final **training** loss, the quantity the degradation problem is about.

```python
from resnet_blocks import DigitsResNet, accuracy, fit, load_digits_images, n_params

X_tr, y_tr, X_te, y_te = load_digits_images(seed=0)
print(f"{'blocks':>6} {'params':>7} {'plain loss':>10} {'resid loss':>10} {'plain acc':>9} {'resid acc':>9}")
for n_blocks in [2, 8, 16]:
    row = {}
    for residual in (False, True):
        torch.manual_seed(0)
        net = DigitsResNet(n_blocks, residual=residual)
        loss = fit(net, X_tr, y_tr, epochs=10, lr=1e-3, seed=0)[-1]
        row[residual] = (loss, accuracy(net, X_te, y_te))
    print(f"{n_blocks:6d} {n_params(net):7d} {row[False][0]:10.3f} {row[True][0]:10.3f} "
          f"{row[False][1]:9.3f} {row[True][1]:9.3f}")
```

```text
blocks  params plain loss resid loss plain acc resid acc
     2    9690      0.651      0.484     0.973     0.978
     8   37722      0.746      0.080     0.793     0.989
    16   75098      1.238      0.041     0.609     0.980
```

This takes about 30 seconds on a laptop CPU; with the single thread set above the numbers should repeat on your machine, but other PyTorch versions can change the last digits. This is one seed, so read the pattern, not the third decimal. The plain network gets *worse* as it gets deeper, on the training set, even though deeper plain networks contain the shallower ones as a special case. The residual network does not degrade with depth; here its training loss keeps falling. Both have identical parameter counts at each depth, and all of them use batch norm, so normalization alone does not fix this.

### Step 6: Inception and squeeze-and-excitation

An Inception module with the sizes of GoogLeNet's first one ("3a"): 192 input channels, 64 channels from the 1×1 branch, a 96-channel reduction then 128 from the 3×3, a 16-channel reduction then 32 from the 5×5, and 32 from the pooling branch. Its parameter count against its formula, against a plain 3×3 convolution with the same 256 output channels, and the SE overhead on a basic block with 32 channels:

```python
from inception_module import InceptionModule, inception_params, inception_macs, se_params
from resnet_blocks import BasicBlock, SqueezeExcite

args = (192, 64, 96, 128, 16, 32, 32)
mod = InceptionModule(*args)
plain = nn.Conv2d(192, 256, 3, padding=1)
print("Inception 3a: output channels", mod.c_out, "| parameters", weights(mod), "| formula", inception_params(*args))
print("plain 3x3, 192 -> 256       : parameters", weights(plain))
print(f"Inception uses {weights(mod) / weights(plain):.0%} of the parameters; multiply-accumulates on 28x28:",
      f"{inception_macs(*args, 28, 28) / 1e6:.0f}M vs {(192 * 256 * 9 * 28 * 28) / 1e6:.0f}M")
print("output shape on a (2, 192, 8, 8) input:", tuple(mod(torch.zeros(2, 192, 8, 8)).shape))

plain_block, se_block = BasicBlock(32, 32), BasicBlock(32, 32, se_reduction=4)
extra = weights(se_block) - weights(plain_block)
print(f"BasicBlock(32): {weights(plain_block)} parameters; with SE (r = 4): {weights(se_block)}; "
      f"overhead {extra} = {se_params(32, 4)} by formula, {extra / weights(plain_block):.1%}")
```

Expected output:

```text
Inception 3a: output channels 256 | parameters 163696 | formula 163696
plain 3x3, 192 -> 256       : parameters 442624
Inception uses 37% of the parameters; multiply-accumulates on 28x28: 128M vs 347M
output shape on a (2, 192, 8, 8) input: (2, 256, 8, 8)
BasicBlock(32): 18560 parameters; with SE (r = 4): 19112; overhead 552 = 552 by formula, 3.0%
```

A plain 3×3 layer needs 442,624 weights to produce 256 channels; the Inception module gets 256 channels from 163,696, about 37%, because the 1×1 reductions make the 3×3 and 5×5 branches thin. The SE block adds 552 weights to a 18,560-weight block, 3%. What SE computes can be checked by hand: the gate is a function of the per-channel means only, and the output is the input times that gate.

```python
import numpy as np

torch.manual_seed(0)
se = SqueezeExcite(8, 4)
x = torch.randn(3, 8, 5, 5)
s = x.mean(dim=(2, 3)).numpy()                                       # squeeze
W1, b1, W2, b2 = (p.detach().numpy() for p in (se.fc1.weight, se.fc1.bias, se.fc2.weight, se.fc2.bias))
gate = 1 / (1 + np.exp(-(np.maximum(s @ W1.T + b1, 0) @ W2.T + b2)))  # excite
by_hand = x.numpy() * gate[:, :, None, None]
print("SE output equals x * gate recomputed in NumPy:", np.allclose(se(x).detach().numpy(), by_hand, atol=1e-6))
print("gates lie in (0, 1):", float(gate.min()) > 0 and float(gate.max()) < 1, "| mean gate", round(float(gate.mean()), 3))
```

Expected output:

```text
SE output equals x * gate recomputed in NumPy: True
gates lie in (0, 1): True | mean gate 0.476
```

Does SE help? Train the 4-block, 16-channel network of Step 5 with and without SE (reduction 4) for 30 epochs, three seeds:

```python
print(f"{'':>10} {'params':>7} {'train loss':>10} {'test acc':>8}")
for name, red in [("ResNet", None), ("ResNet + SE", 4)]:
    r = []
    for seed in range(3):
        torch.manual_seed(seed)
        net = DigitsResNet(4, width=16, se_reduction=red)
        loss = fit(net, X_tr, y_tr, epochs=30, lr=1e-3, seed=seed)[-1]
        r.append((loss, accuracy(net, X_te, y_te)))
    r = np.mean(r, axis=0)
    print(f"{name:>10} {n_params(net):>7} {r[0]:>10.4f} {r[1]:>8.3f}")
```

Expected output:

```text
            params train loss test acc
    ResNet   19034     0.0544    0.977
ResNet + SE   19626     0.0530    0.973
```

On this toy the answer is no: the two are indistinguishable. The 8×8 digits have no cluttered backgrounds for channel attention to suppress, and a network this small has few channels to choose between. SE earned its place on ImageNet-scale networks; test it on yours rather than assuming it helps.

### Step 7: parameters, multiply-accumulates and latency of whole networks

`arch_costs.py` builds VGG-11, MobileNet v1 (width multiplier 1) and, from `resnet_blocks`, ResNet-18, all for 224×224 images, and counts their parameters and multiply-accumulates (MACs) with a forward hook on every convolution and linear layer.

```python
from arch_costs import vgg11, mobilenet_v1, count_params, count_macs, latency_ms
from resnet_blocks import resnet18

nets = {"VGG-11": vgg11(), "ResNet-18": resnet18(), "MobileNet v1": mobilenet_v1()}
print(f"{'':>13} {'params (M)':>10} {'GMACs':>6}")
for name, m in nets.items():
    print(f"{name:>13} {count_params(m) / 1e6:>10.1f} {count_macs(m, (3, 224, 224)) / 1e9:>6.2f}")
print("latency, batch 1 on this CPU, ms:", ", ".join(f"{n} {latency_ms(m, (3, 224, 224)):.0f}" for n, m in nets.items()), "(varies)")
```

Expected output:

```text
              params (M)  GMACs
       VGG-11      132.9   7.61
    ResNet-18       11.7   1.81
 MobileNet v1        4.2   0.57
latency, batch 1 on this CPU, ms: VGG-11 187, ResNet-18 41, MobileNet v1 19 (varies)
```

VGG-11 has 11 times the parameters of ResNet-18 (most of them in the first fully connected layer, 512·7·7·4096 weights) and four times the MACs; MobileNet has a third of ResNet-18's MACs and a third of its parameters. The latency line follows the MACs here but not exactly: the ratios between networks depend on the hardware, the batch size and the library, so measure on the machine you will deploy to.

### Step 8: why training needs more memory than inference

`saved_activation_bytes` runs one forward pass inside `torch.autograd.graph.saved_tensors_hooks`, which calls a function for every tensor autograd saves for backward. We count each distinct tensor once (a ReLU output that is also the next layer's input is one tensor) and skip the parameters. First the check on a small CNN where the answer can be written down: conv(3→8) → ReLU → conv(8→16) → ReLU → flatten → linear, on 8×8 images. Backward needs the input of the first conv, the output of the first ReLU (the second conv's input), and the output of the second ReLU (the linear layer's input):

```python
from arch_costs import saved_activation_bytes, peak_inference_bytes, training_memory_bytes

small = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(),
                      nn.Flatten(), nn.Linear(16 * 8 * 8, 10))
for B in (1, 5):
    measured = saved_activation_bytes(small, torch.randn(B, 3, 8, 8))
    formula = B * (3 + 8 + 16) * 8 * 8 * 4
    print(f"B = {B}: measured {measured} bytes, formula 4 * B * (3 + 8 + 16) * 64 = {formula}")
```

Expected output:

```text
B = 1: measured 6912 bytes, formula 4 * B * (3 + 8 + 16) * 64 = 6912
B = 5: measured 34560 bytes, formula 4 * B * (3 + 8 + 16) * 64 = 34560
```

Now ResNet-18 on 224×224 images in float32 (4 bytes per number). Measured with batches of 1 and 4, then the training memory the sum implies at batch 32:

```python
net18 = resnet18()
rows = {}
for B in (1, 4):
    x = torch.randn(B, 3, 224, 224)
    rows[B] = (saved_activation_bytes(net18, x) / 1e6, peak_inference_bytes(net18, x) / 1e6)
    print(f"B = {B}: saved for backward {rows[B][0]:7.1f} MB | inference peak (largest input + output pair) {rows[B][1]:6.1f} MB")
per_image = rows[4][0] / 4
mem = training_memory_bytes(net18, torch.randn(1, 3, 224, 224))
print(f"parameters {mem['parameters'] / 1e6:.0f} MB, gradients {mem['gradients'] / 1e6:.0f} MB, "
      f"Adam state {mem['optimizer'] / 1e6:.0f} MB, activations about {per_image:.1f} MB per image")
B = 32
print(f"training at B = {B}: about {(mem['parameters'] + mem['gradients'] + mem['optimizer']) / 1e6 + per_image * B:.0f} MB; "
      f"inference at B = {B}: about {mem['parameters'] / 1e6 + rows[4][1] / 4 * B:.0f} MB")
```

Expected output:

```text
B = 1: saved for backward    22.3 MB | inference peak (largest input + output pair)    6.4 MB
B = 4: saved for backward    88.8 MB | inference peak (largest input + output pair)   25.7 MB
parameters 47 MB, gradients 47 MB, Adam state 94 MB, activations about 22.2 MB per image
training at B = 32: about 897 MB; inference at B = 32: about 252 MB
```

Activation memory grows with the batch, the rest does not. At batch 32 training needs about 3.5 times the memory of inference (897 MB against 252 MB here), and the activations are the biggest piece (about 710 MB of the 897), which is why training at a large batch runs out of GPU memory first and why tricks that trade compute for memory exist ([14.5](../../14-ml-production/05-distributed-training/README.md)).

### Step 9: a reversible block

`RevBlock(channels)` splits the channels in two and applies y₁ = x₁ + F(x₂), y₂ = x₂ + G(y₁), with F and G two-layer convolutions. `inverse` recovers the input from the output, and `reversible_forward` runs a stack of blocks while keeping only the last output for backward; each block's input is recomputed in the backward pass. Check the inversion, the gradients against ordinary autograd, and the activation memory:

```python
from revnet import RevBlock, reversible_forward

torch.manual_seed(0)
blocks = [RevBlock(8).double() for _ in range(5)]
params = [p for b in blocks for p in b.parameters()]
x = torch.randn(2, 8, 6, 6, dtype=torch.double, requires_grad=True)

y = x
for b in blocks:
    y = b(y)
back = y.detach()
for b in reversed(blocks):
    back = b.inverse(back)
print("inverse recovers the input, max error:", f"{(back - x.detach()).abs().max().item():.1e}")

y.pow(2).sum().backward()                                     # ordinary autograd
grads_ref, dx_ref = [p.grad.clone() for p in params], x.grad.clone()
for p in params:
    p.grad = None
x2 = x.detach().clone().requires_grad_(True)
y2 = reversible_forward(blocks, x2)                           # keeps only the last output
y2.pow(2).sum().backward()
print("same output:", torch.allclose(y, y2), "| max gradient difference, weights:",
      f"{max((a - p.grad).abs().max().item() for a, p in zip(grads_ref, params)):.1e}",
      "| input:", f"{(dx_ref - x2.grad).abs().max().item():.1e}")

from torch import nn

class Stack(nn.Module):
    def __init__(self, n, reversible):
        super().__init__()
        self.blocks, self.reversible = nn.ModuleList([RevBlock(32) for _ in range(n)]), reversible

    def forward(self, x):
        if self.reversible:
            return reversible_forward(list(self.blocks), x)
        for b in self.blocks:
            x = b(x)
        return x

xin = torch.randn(4, 32, 16, 16, requires_grad=True)
print(f"{'blocks':>6} {'ordinary (bytes)':>16} {'reversible (bytes)':>18}   (one activation tensor is {xin.numel() * 4} bytes)")
for n in (2, 8, 16):
    print(f"{n:>6} {saved_activation_bytes(Stack(n, False), xin):>16} {saved_activation_bytes(Stack(n, True), xin):>18}")
```

Expected output:

```text
inverse recovers the input, max error: 4.4e-16
same output: True | max gradient difference, weights: 1.1e-14 | input: 0.0e+00
blocks ordinary (bytes) reversible (bytes)   (one activation tensor is 131072 bytes)
     2           655360             131072
     8          2621440             131072
    16          5242880             131072
```

Both give the same output and the same gradients up to rounding, with the input recovered to rounding error. The ordinary stack keeps 2.5 tensors' worth of activations per block, so its memory grows with depth; the reversible stack keeps one tensor, the final output, however many blocks there are. The price is compute: backward runs each block's forward pass a second time, about a third more work. The input of a reversible stack must require gradients, since the blocks' parameters are reached through the blocks rather than as inputs of the autograd function.

## Use it

Torchvision's `torchvision.models.resnet18()` is the standard ResNet-18. We do not depend on torchvision here, but `resnet18()` in `src/` stacks our `BasicBlock` in the same layout (7×7 stride-2 stem, max-pool, four stages of two blocks at 64, 128, 256 and 512 channels, global average pooling, a 1000-way linear layer). If every piece matches, the parameter count must match the published model's 11,689,512 exactly.

```python
from resnet_blocks import resnet18

net18 = resnet18().eval()
print("parameters:", f"{n_params(net18):,}")
with torch.no_grad():
    print("logits:", tuple(net18(torch.zeros(1, 3, 224, 224)).shape))
```

```text
parameters: 11,689,512
logits: (1, 1000)
```

With torchvision installed you would get pretrained weights in one line, and fine-tune them, which [10.1](../../10-applied-domains/01-image-classification-and-transfer/README.md) covers:

```python
# no-run: optional, needs `pip install torchvision` and downloads about 45 MB of weights
from torchvision.models import resnet18, ResNet18_Weights
model = resnet18(weights=ResNet18_Weights.DEFAULT)
```

After ResNet, the main lines of development were DenseNet, which concatenates every earlier feature map instead of adding ([Huang et al. 2017](#references)); MobileNet's depthwise-separable convolutions for phones ([Howard et al. 2017](#references)); EfficientNet, which scales depth, width and resolution together ([Tan & Le 2019](#references)); and ConvNeXt, which modernized a ResNet with Transformer-era choices and was competitive with Vision Transformers (Swin) of similar size ([Liu et al. 2022](#references)). All of them keep shortcuts.

## Common mistakes

- **Adding tensors of different shapes.** If a block changes channels or uses stride 2, the identity shortcut no longer fits. PyTorch may raise an error, or worse, broadcast silently when one dimension is 1. Use a projection shortcut, and assert shapes when you write a new block.
- **Forgetting `model.eval()`.** In training mode batch norm uses the statistics of the current batch; at test time it must use the running averages. Evaluating in train mode gives noisy accuracy that depends on the batch size and composition.
- **Bias before batch norm.** A conv bias directly followed by BN is wasted: BN subtracts the mean, so the bias cancels. ResNets use `bias=False` in those convs.
- **Reading deeper-is-worse as overfitting.** If the training loss is higher for the deeper model, this is an optimization problem (degradation), and more data or regularization will not help. Check the training loss before reaching for dropout.
- **Assuming residual means unbounded depth for free.** Residual networks still need sensible initialization and normalization; the shortcut makes depth trainable, not free in compute or memory.

## Summary

- AlexNet (2012) made deep CNNs win ImageNet; VGG showed stacked 3×3 kernels are cheaper than large kernels for the same receptive field; Inception used 1×1 convolutions to shrink channels.
- A 1×1 convolution is a linear layer over channels at each pixel; a depthwise-separable conv splits spatial filtering from channel mixing.
- Residual block: y = σ(F(x) + S(x)), with S the identity or a 1×1 projection when the shape changes.
- The identity path gives the gradient a direct route: ∂x_L/∂x_l = I + (terms from the blocks), so depth no longer degrades training.
- Global average pooling replaces huge dense heads: ResNet-18 has 11.7 M parameters, VGG-16 about 138 M.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- He, K., Zhang, X., Ren, S., Sun, J. (2016). Deep residual learning for image recognition. *CVPR 2016*, 770–778. https://doi.org/10.1109/CVPR.2016.90 (arXiv:1512.03385)
- He, K., Zhang, X., Ren, S., Sun, J. (2016b). Identity mappings in deep residual networks. *ECCV 2016*. https://arxiv.org/abs/1603.05027
- Krizhevsky, A., Sutskever, I., Hinton, G. E. (2012). ImageNet classification with deep convolutional neural networks. *Advances in Neural Information Processing Systems 25*. https://papers.nips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html
- LeCun, Y., Bottou, L., Bengio, Y., Haffner, P. (1998). Gradient-based learning applied to document recognition. *Proceedings of the IEEE*, 86(11), 2278–2324. https://doi.org/10.1109/5.726791
- Simonyan, K., Zisserman, A. (2015). Very deep convolutional networks for large-scale image recognition. *ICLR 2015*. https://arxiv.org/abs/1409.1556
- Lin, M., Chen, Q., Yan, S. (2014). Network in network. *ICLR 2014*. https://arxiv.org/abs/1312.4400
- Szegedy, C., et al. (2015). Going deeper with convolutions. *CVPR 2015*. https://arxiv.org/abs/1409.4842
- Ioffe, S., Szegedy, C. (2015). Batch normalization: Accelerating deep network training by reducing internal covariate shift. *ICML 2015*. https://arxiv.org/abs/1502.03167
- Goyal, P., et al. (2017). Accurate, large minibatch SGD: Training ImageNet in 1 hour. arXiv:1706.02677. https://arxiv.org/abs/1706.02677
- Howard, A. G., et al. (2017). MobileNets: Efficient convolutional neural networks for mobile vision applications. arXiv:1704.04861. https://arxiv.org/abs/1704.04861
- Huang, G., Liu, Z., van der Maaten, L., Weinberger, K. Q. (2017). Densely connected convolutional networks. *CVPR 2017*. https://arxiv.org/abs/1608.06993
- Tan, M., Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. *ICML 2019*. https://arxiv.org/abs/1905.11946
- Liu, Z., Mao, H., Wu, C.-Y., Feichtenhofer, C., Darrell, T., Xie, S. (2022). A ConvNet for the 2020s. *CVPR 2022*. https://arxiv.org/abs/2201.03545
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*, O'Reilly. Chapter 12, sections on CNN architectures.
- Hu, J., Shen, L., Sun, G. (2018). Squeeze-and-excitation networks. *CVPR 2018*, 7132–7141. https://arxiv.org/abs/1709.01507
- Gomez, A. N., Ren, M., Urtasun, R., Grosse, R. B. (2017). The reversible residual network: backpropagation without storing activations. *NeurIPS 2017*. https://arxiv.org/abs/1707.04585
