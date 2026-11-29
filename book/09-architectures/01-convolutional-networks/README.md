# 9.1 Convolutional neural networks

> Track: **Core** · Time: ~75 min · Prerequisites: [8.2 Multilayer perceptrons](../../08-deep-learning-core/02-multilayer-perceptron/README.md), [8.5 PyTorch essentials](../../08-deep-learning-core/05-pytorch-essentials/README.md), [2.3 Matrices and linear maps](../../02-math-foundations/03-matrices-and-linear-maps/README.md)
>
> You will be able to: compute a 2-D convolution by hand and in code (loops, then im2col) that matches PyTorch to 1e-10, predict output sizes and receptive fields from a layer list, and train a small CNN on 8×8 digits in seconds.

**Origin.** Hubel and Wiesel found neurons in the cat visual cortex that respond to edges in small patches of the visual field ([Hubel & Wiesel 1962](#references)). Fukushima turned that idea into a layered network of local feature detectors, the neocognitron ([Fukushima 1980](#references)), and LeCun and colleagues trained such networks end to end with backpropagation, first on handwritten zip codes ([LeCun et al. 1989](#references)) and then as LeNet-5 for reading cheques ([LeCun et al. 1998](#references)).

## Why this matters

Feed a 224×224 colour image to a dense layer with 1,000 units and that one layer needs 224·224·3·1,000 ≈ 150 million weights. It also has to learn "a cat ear" separately at every position in the image, because nothing tells it that the top-left corner and the bottom-right corner obey the same rules. Convolutional layers fix both problems with two assumptions that hold for images, audio and many other signals: what matters is local, and the same pattern can appear anywhere. CNNs carried computer vision from the 2012 ImageNet result ([9.2](../02-modern-cnns-and-resnets/README.md)) to today, and the same sliding-window operation shows up inside speech models, time-series models and the patch embedding of Vision Transformers.

## Intuition

A **kernel** (or filter) is a small grid of weights, say 3×3. Slide it over the image. At each position, multiply the 9 kernel weights by the 9 pixels underneath and add them up. That sum is one pixel of the output, called a **feature map**. A kernel with weights that are negative on the left and positive on the right produces large outputs wherever brightness jumps from left to right: it is a vertical-edge detector.

A worked example. Input X (3×4) and kernel K (2×2):

```text
X = 1 2 0 1        K = 1  0
    0 1 3 1            0 -1
    2 1 0 2
```

Put K on the top-left 2×2 patch `[[1,2],[0,1]]`: 1·1 + 2·0 + 0·0 + 1·(−1) = 0. Shift one column right, patch `[[2,0],[1,3]]`: 2 − 3 = −1. Doing every position gives a 2×3 output:

```text
Y =  0  -1  -1
    -1   1   1
```

Check the bottom-right entry yourself: patch `[[3,1],[0,2]]` gives 3 − 2 = 1.

Three facts follow from the sliding picture:

1. **Sparse connections.** Each output looks at only 4 inputs here (9 for a 3×3 kernel), not all of them.
2. **Weight sharing.** Every output position uses the same 4 weights. A 3×3 layer from 1 to 16 channels has 16·9 + 16 = 160 parameters whatever the image size.
3. **Equivariance to shifts.** Shift the input one pixel right and the feature map shifts one pixel right, with the same values. A detector learned in one place works everywhere.

Stacking layers grows what each output "sees". After two 3×3 layers an output depends on a 5×5 patch of the input; after three, 7×7. **Pooling** (taking the max or mean over small windows) shrinks the map and makes the output a little less sensitive to exact positions.

```mermaid
flowchart LR
    A["image<br/>1×8×8"] --> B["conv 3×3, 16 filters<br/>+ ReLU<br/>16×8×8"]
    B --> C["conv 3×3, 32 filters<br/>+ ReLU<br/>32×8×8"]
    C --> D["max-pool 2×2<br/>32×4×4"]
    D --> E["flatten<br/>512"]
    E --> F["linear<br/>10 class scores"]
```

That diagram is the network we train at the end of this chapter.

## The idea, precisely

**Single channel.** For an input X (H×W) and kernel K (k×k), the output is

```text
Y[i, j] = Σ_{u=0}^{k-1} Σ_{v=0}^{k-1} K[u, v] · X[i + u, j + v]
```

Mathematicians call this cross-correlation. True convolution flips the kernel (`X[i − u, j − v]`). Since the kernel is learned, the flip makes no difference to what a network can represent, and every deep learning library computes the unflipped version while calling it convolution. We do the same.

**Many channels.** Real inputs have C channels (3 for RGB, 16 after a 16-filter layer). A layer with O output channels has a weight tensor W of shape (O, C, k, k) and a bias b of length O:

```text
Y[o, i, j] = b[o] + Σ_{c=0}^{C-1} Σ_u Σ_v W[o, c, u, v] · X[c, i·s + u·d, j·s + v·d]
```

Each output channel sums over **all** input channels. Three extra knobs appear in the indices:

- **stride s**: move the kernel s pixels at a time (s = 2 halves the size).
- **padding p**: add p rows and columns of zeros around the border before sliding, so border pixels get used and the size can stay the same.
- **dilation d**: spread the kernel taps d pixels apart, covering a wider area with the same number of weights.

**Output size.** A dilated kernel covers `d(k − 1) + 1` input positions; call that the span. The padded input has `n + 2p` positions, and the first window starts at 0. The last start position must leave room for the span, so valid starts are 0, s, 2s, ... up to `n + 2p − span`. Counting them:

```text
n_out = floor( (n + 2p − d(k − 1) − 1) / s ) + 1
```

Examples with n = 8: a 3×3 kernel, p = 1, s = 1 gives (8 + 2 − 3)/1 + 1 = 8 ("same" padding). The same with s = 2 gives floor(7/2) + 1 = 4.

**Parameters.** A k×k layer from C to O channels has `O·C·k² + O` parameters. A dense layer between the same two feature maps, flattened, would need `(C·H·W)·(O·H'·W') + O·H'·W'`.

**Receptive field.** The receptive field of an output unit is the patch of the input that can affect it. Track two numbers through the layers, starting from r = 1 (one pixel sees itself) and j = 1. Here j, the **jump**, is how many input pixels apart two neighbouring units of the current layer are. A layer with kernel k and stride s does

```text
r ← r + (k − 1) · j        (k − 1 extra neighbours, each j input pixels apart)
j ← j · s
```

Dilation acts like a kernel of size d(k − 1) + 1 here. Pooling layers count too: a 2×2 pool with stride 2 is (k = 2, s = 2).

**im2col.** The loops above are slow in Python. Notice that every output value is a dot product between the flattened weights `W[o]` (length C·k²) and one flattened input patch (also length C·k²). Copy every patch into a column of a matrix `cols` of shape (C·k², L), where L = H_out·W_out is the number of positions. Then the whole layer is one matrix product:

```text
Y (O × L) = W.reshape(O, C·k²) @ cols (C·k² × L)
```

This "image to column" trick costs extra memory (each pixel is copied up to k² times) but turns convolution into the operation hardware is best at. It was used to put CNNs on GPUs ([Chellapilla et al. 2006](#references)) and is still one of the strategies inside libraries, next to FFT and Winograd methods.

## Build it

The full code lives in [`src/conv2d_scratch.py`](src/conv2d_scratch.py) and [`src/digits_cnn.py`](src/digits_cnn.py).

### Step 1: the definition, for one channel

```python
import numpy as np

def conv2d_single(x, k):
    """Valid cross-correlation of a 2-D array with a 2-D kernel (stride 1, no padding)."""
    kh, kw = k.shape
    out = np.zeros((x.shape[0] - kh + 1, x.shape[1] - kw + 1))
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            out[i, j] = np.sum(k * x[i:i + kh, j:j + kw])
    return out

X = np.array([[1, 2, 0, 1],
              [0, 1, 3, 1],
              [2, 1, 0, 2]], dtype=float)
K = np.array([[1, 0],
              [0, -1]], dtype=float)
print(conv2d_single(X, K))
```

```text
[[ 0. -1. -1.]
 [-1.  1.  1.]]
```

This matches the hand computation.

### Step 2: all the knobs, checked against PyTorch

`conv2d_loops` in `src/` is the multi-channel formula with stride, padding and dilation, written as seven nested loops so that each index is visible. We compare it with `torch.nn.functional.conv2d` on random data.

```python
import torch
import torch.nn.functional as F
from conv2d_scratch import conv2d_loops, conv2d_im2col, conv_output_size

rng = np.random.default_rng(0)
x = rng.normal(size=(2, 3, 7, 9))        # batch 2, 3 channels, 7x9
w = rng.normal(size=(4, 3, 3, 3))        # 4 filters of shape 3x3x3
b = rng.normal(size=4)

ours = conv2d_loops(x, w, b, stride=2, padding=1, dilation=2)
ref = F.conv2d(torch.tensor(x), torch.tensor(w), torch.tensor(b), stride=2, padding=1, dilation=2).numpy()
print("shape:", ours.shape)
print("max abs difference below 1e-10:", float(np.abs(ours - ref).max()) < 1e-10)
print("formula:", conv_output_size(7, 3, stride=2, padding=1, dilation=2),
      conv_output_size(9, 3, stride=2, padding=1, dilation=2))
```

```text
shape: (2, 4, 3, 4)
max abs difference below 1e-10: True
formula: 3 4
```

Check the first number by hand: span = 2·(3 − 1) + 1 = 5, so floor((7 + 2 − 5)/2) + 1 = 3.

### Step 3: im2col

`im2col` builds the column matrix with one slice per kernel offset (u, v) instead of one per output position, so the Python loop runs only k² times.

```python
from conv2d_scratch import im2col

cols = im2col(x, 3, 3, stride=2, padding=1, dilation=2)
print("cols shape (N, C*k*k, L):", cols.shape)
fast = conv2d_im2col(x, w, b, stride=2, padding=1, dilation=2)
print("matches PyTorch:", np.allclose(fast, ref, atol=1e-10))
print("same layout as F.unfold:",
      np.allclose(cols, F.unfold(torch.tensor(x), 3, dilation=2, padding=1, stride=2).numpy()))
```

```text
cols shape (N, C*k*k, L): (2, 27, 12)
matches PyTorch: True
same layout as F.unfold: True
```

27 = 3 channels × 3 × 3 weights per patch, and 12 = 3 × 4 output positions. Now the speed difference, on a batch the size of a small image dataset:

```python
import time

xb = rng.normal(size=(8, 3, 32, 32))
wb = rng.normal(size=(16, 3, 3, 3))
t0 = time.perf_counter(); slow = conv2d_loops(xb, wb, padding=1); t_loops = time.perf_counter() - t0
t0 = time.perf_counter(); fast = conv2d_im2col(xb, wb, padding=1); t_cols = time.perf_counter() - t0
assert np.allclose(slow, fast)
print(f"loops {t_loops:.2f} s, im2col {t_cols * 1000:.1f} ms, about {t_loops / t_cols:,.0f}x faster")
```

On a laptop the loops take around a second and im2col a millisecond or two, a speedup of several hundred times. Your timings will differ; the answer will not.

### Step 4: pooling

Max-pooling with a k×k window and stride k keeps the largest value in each window, independently per channel. It reuses im2col by treating each channel as its own one-channel image.

```python
from conv2d_scratch import max_pool2d

fm = np.arange(16, dtype=float).reshape(1, 1, 4, 4)
print(fm[0, 0])
print(max_pool2d(fm, 2)[0, 0])
print("matches PyTorch:", np.allclose(max_pool2d(xb, 2), F.max_pool2d(torch.tensor(xb), 2).numpy()))
```

```text
[[ 0.  1.  2.  3.]
 [ 4.  5.  6.  7.]
 [ 8.  9. 10. 11.]
 [12. 13. 14. 15.]]
[[ 5.  7.]
 [13. 15.]]
matches PyTorch: True
```

Pooling has no parameters. If a feature moves by one pixel but stays inside its window, the pooled output does not change, which gives a small amount of shift invariance on top of the equivariance of the convolutions.

### Step 5: receptive field

```python
from conv2d_scratch import receptive_field

stacks = {
    "one 3x3": [(3, 1)],
    "three 3x3": [(3, 1)] * 3,
    "our digits CNN (3x3, 3x3, pool 2)": [(3, 1), (3, 1), (2, 2)],
    "LeNet-5 style (5x5, pool 2, 5x5, pool 2)": [(5, 1), (2, 2), (5, 1), (2, 2)],
    "stride-2 stem (7x7/2, pool 3/2)": [(7, 2), (3, 2)],
}
for name, layers in stacks.items():
    r, j = receptive_field(layers)
    print(f"{name:42s} receptive field {r:2d}, jump {j}")
```

```text
one 3x3                                    receptive field  3, jump 1
three 3x3                                  receptive field  7, jump 1
our digits CNN (3x3, 3x3, pool 2)          receptive field  6, jump 2
LeNet-5 style (5x5, pool 2, 5x5, pool 2)   receptive field 16, jump 4
stride-2 stem (7x7/2, pool 3/2)            receptive field 11, jump 4
```

The tests in [`tests/test_conv2d.py`](tests/test_conv2d.py) check this formula against autograd: they push a gradient back from one output unit and measure how wide the region of non-zero input gradients is. The digits CNN's units see 6×6 of an 8×8 image before the dense layer combines them, which is why that small network is enough here.

### Step 6: a CNN on 8×8 digits

scikit-learn ships 1,797 handwritten digits as 8×8 images with values 0 to 16. We scale them to [0, 1], keep 25% for testing and train the network from the diagram with Adam for 15 epochs.

```python
from digits_cnn import DigitsCNN, accuracy, count_params, load_digit_tensors, train_classifier

X_tr, y_tr, X_te, y_te = load_digit_tensors(seed=0)
print("train", tuple(X_tr.shape), "test", tuple(X_te.shape))

torch.manual_seed(0)
cnn = DigitsCNN()
losses = train_classifier(cnn, X_tr, y_tr, epochs=15, lr=3e-3, seed=0)
print("parameters:", count_params(cnn))
print("loss, first and last epoch:", round(losses[0], 3), round(losses[-1], 3))
print("test accuracy:", round(accuracy(cnn, X_te, y_te), 3))
```

```text
train (1347, 1, 8, 8) test (450, 1, 8, 8)
parameters: 9930
loss, first and last epoch: 1.983 0.014
test accuracy: 0.98
```

This takes a couple of seconds on a CPU. The exact last digits can differ slightly across PyTorch versions and machines. The parameter count is 160 + 4,640 + 5,130 = 9,930: two convolution layers by the formula `O·C·k² + O`, then 512·10 + 10 for the head.

## Use it

In practice you write `nn.Conv2d` and `nn.MaxPool2d`, and the library picks a fast algorithm. To compare a CNN with a plain MLP fairly, give the MLP a similar number of parameters and the same training loop. Then test both on digits shifted one pixel to the right, something neither saw during training.

```python
from torch import nn

torch.manual_seed(0)
mlp = nn.Sequential(nn.Flatten(), nn.Linear(64, 100), nn.ReLU(), nn.Linear(100, 10))
train_classifier(mlp, X_tr, y_tr, epochs=15, lr=3e-3, seed=0)

X_shift = torch.roll(X_te, shifts=1, dims=3)
X_shift[..., 0] = 0.0                       # the column that wrapped around becomes blank

print(f"{'model':5s} {'params':>6s} {'test':>6s} {'shifted':>8s}")
for name, m in [("CNN", cnn), ("MLP", mlp)]:
    print(f"{name:5s} {count_params(m):6d} {accuracy(m, X_te, y_te):6.3f} {accuracy(m, X_shift, y_te):8.3f}")
```

```text
model params   test  shifted
CNN     9930  0.980    0.649
MLP     7510  0.967    0.442
```

Two lessons. First, on clean digits the CNN scores slightly higher than the MLP (one seed; the gap is a few images, so do not read much into it). Second, both lose a lot on shifted digits, the CNN less, and that gap is the real lesson. Its convolutions are shift-equivariant, but the final dense layer reads each pooled position with its own weights, so a shift that moves features into different pooling cells still changes the answer. Global average pooling ([9.2](../02-modern-cnns-and-resnets/README.md)) and data augmentation ([8.10](../../08-deep-learning-core/10-regularization-for-deep-nets/README.md)) are the usual fixes. Shift equivariance is a property of the convolution, not a guarantee about the whole network.

## Common mistakes

- **Mixing up the formula's floor.** With stride 2, n = 8, k = 3, p = 0 the output is floor(5/2) + 1 = 3; the windows cover columns 0..2, 2..4 and 4..6, so column 7 is never read. PyTorch silently drops it. If the size you expected is off by one, check the floor.
- **Wrong tensor layout.** PyTorch wants (N, C, H, W). An image loaded as (H, W, C) and passed straight in gives an error at best and a nonsense model at worst. `x.permute(0, 3, 1, 2)` fixes it.
- **Forgetting that every filter spans all input channels.** A 3×3 layer from 64 to 128 channels has 128·64·9 weights, not 128·9. Parameter and memory estimates off by a factor of C come from this.
- **Expecting full translation invariance.** As the table above shows, a CNN with a flatten-and-dense head is only partly robust to shifts.
- **Hand-written convolutions that flip the kernel.** `scipy.signal.convolve2d` flips; `scipy.signal.correlate2d` and PyTorch do not. If your scratch version matches PyTorch only for symmetric kernels, this is why.

## Summary

- A conv layer slides a small learned kernel over the input; each output channel sums over all input channels: `Y[o,i,j] = b[o] + Σ_{c,u,v} W[o,c,u,v] X[c, i·s + u·d, j·s + v·d]`.
- Output size: `floor((n + 2p − d(k − 1) − 1)/s) + 1`. Parameters: `O·C·k² + O`, independent of image size.
- Sparse connections, weight sharing and shift equivariance are why CNNs need far fewer parameters than dense nets on images.
- Receptive field: `r ← r + (k − 1)·j`, `j ← j·s`. Three 3×3 layers see 7×7.
- im2col turns convolution into one matrix multiply, trading memory for speed.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Hubel, D. H., Wiesel, T. N. (1962). Receptive fields, binocular interaction and functional architecture in the cat's visual cortex. *The Journal of Physiology*, 160(1), 106–154. https://doi.org/10.1113/jphysiol.1962.sp006837
- Fukushima, K. (1980). Neocognitron: A self-organizing neural network model for a mechanism of pattern recognition unaffected by shift in position. *Biological Cybernetics*, 36(4), 193–202. https://doi.org/10.1007/BF00344251
- LeCun, Y., Boser, B., Denker, J. S., Henderson, D., Howard, R. E., Hubbard, W., Jackel, L. D. (1989). Backpropagation applied to handwritten zip code recognition. *Neural Computation*, 1(4), 541–551. https://doi.org/10.1162/neco.1989.1.4.541
- LeCun, Y., Bottou, L., Bengio, Y., Haffner, P. (1998). Gradient-based learning applied to document recognition. *Proceedings of the IEEE*, 86(11), 2278–2324. https://doi.org/10.1109/5.726791
- Chellapilla, K., Puri, S., Simard, P. (2006). High performance convolutional neural networks for document processing. *Tenth International Workshop on Frontiers in Handwriting Recognition*, La Baule, France.
- Dumoulin, V., Visin, F. (2016). A guide to convolution arithmetic for deep learning. arXiv:1603.07285. https://arxiv.org/abs/1603.07285
- Goodfellow, I., Bengio, Y., Courville, A. (2016). *Deep Learning*, MIT Press. Chapter 9, "Convolutional Networks". https://www.deeplearningbook.org
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*, O'Reilly. Chapter 12, "Deep Computer Vision Using Convolutional Neural Networks".
- PyTorch documentation: `torch.nn.Conv2d` (output-shape formula). https://pytorch.org/docs/stable/generated/torch.nn.Conv2d.html
