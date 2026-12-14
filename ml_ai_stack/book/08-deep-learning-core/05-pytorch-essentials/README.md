# 8.5 PyTorch essentials

> Track: **Core** · Time: ~90 min · Prerequisites: [8.4 An autograd engine from scratch](../04-autograd-from-scratch/README.md), [0.6 NumPy essentials](../../00-start-here/06-numpy-essentials/README.md)
>
> You will be able to: create and reshape tensors without surprises about dtype, views and broadcasting; use autograd, `no_grad` and `detach` correctly; define a model as an `nn.Module`; feed it with a `Dataset` and `DataLoader`; and write, from memory, a training loop that you can prove matches a hand-written one.

**Origin.** PyTorch was released by Facebook AI Research in 2017 and described in [Paszke et al. 2019](#references). It grew out of the Lua library Torch, and its define-by-run autograd (the graph is recorded as ordinary Python code runs, as in the engine of [8.4](../04-autograd-from-scratch/README.md)) followed Chainer ([Tokui et al. 2015](#references)). This chapter uses PyTorch 2.x (checked with 2.15, as of November 2026).

## Why this matters

From here on, every chapter that trains a network uses PyTorch. Almost every PyTorch bug a beginner hits comes from five places: a float64 array where float32 was expected, a view that silently shares memory, an operation that broadcasts when you thought it would fail, gradients that accumulate because nobody zeroed them, and a model left in training mode during evaluation. This chapter covers each one, and ends with a training loop you will reuse for the rest of the book.

## Intuition

PyTorch is three layers stacked on each other:

1. **Tensors**: NumPy-like arrays that can also live on a GPU.
2. **Autograd**: tensors that remember how they were computed, so `.backward()` can differentiate them (exactly the engine of 8.4, written in C++).
3. **Building blocks**: `nn.Module` for models, `torch.optim` for update rules, `Dataset` and `DataLoader` for feeding data in batches.

The training loop glues them together, and it is the same five lines for every model in this book:

```text
for xb, yb in loader:              # 1. get a batch
    optimizer.zero_grad()          # 2. clear old gradients
    loss = loss_fn(model(xb), yb)  # 3. forward pass, recording the graph
    loss.backward()                # 4. backward pass, filling p.grad
    optimizer.step()               # 5. update every parameter
```

## The idea, precisely

**Tensors.** A tensor has a `shape`, a `dtype` and a `device`. The defaults matter:

| created from | default dtype |
| --- | --- |
| Python floats, `torch.randn`, `torch.zeros` | `torch.float32` |
| Python ints | `torch.int64` |
| a NumPy float array | `torch.float64` (NumPy's default) |

Neural network weights are float32 by default, labels for classification losses must be int64 (`torch.long`), and passing float64 inputs to a float32 `nn.Linear` raises a dtype error (elementwise operations instead promote silently to float64). `torch.from_numpy(a)` shares memory with `a` (no copy), so changing one changes the other; `torch.tensor(a)` copies.

Many operations (`view`, slicing, `transpose`, `.T`) return a **view**: a new tensor object pointing at the same memory with different shape or strides. Writing into a view writes into the original. `reshape` returns a view when it can and a copy otherwise; `.clone()` always copies.

**Broadcasting** follows NumPy's rule: align shapes from the right; two sizes are compatible if they are equal or one of them is 1; a missing dimension counts as 1. So (64, 10) + (10,) works, (64, 10) + (64,) fails, and (64, 1) + (1, 10) silently becomes (64, 10), which is the classic way to create a wrong loss from a target shaped (N,) and a prediction shaped (N, 1).

**Autograd.** A tensor created with `requires_grad=True` is a **leaf**; any tensor computed from it records its `grad_fn`. Calling `.backward()` on a scalar walks the graph and *adds* each gradient into the leaves' `.grad`. Three tools control recording:

- `with torch.no_grad():` computes without recording a graph. Use it for evaluation and for manual parameter updates.
- `t.detach()` returns a tensor with the same data that is cut off from the graph; gradients will not flow through it.
- `model.eval()` / `model.train()` do *not* affect autograd. They switch layers such as dropout and batch norm between their training and evaluation behaviour ([8.9](../09-normalization/README.md), [8.10](../10-regularization-for-deep-nets/README.md)).

**Modules.** An `nn.Module` is a container of parameters and sub-modules with a `forward` method. Assigning an `nn.Parameter` or another module as an attribute in `__init__` registers it, so `model.parameters()` finds it and `model.state_dict()` saves it. You call `model(x)`, not `model.forward(x)`: the call runs hooks and then `forward`.

**Data.** A map-style `Dataset` needs `__len__` and `__getitem__(i)` returning one example. A `DataLoader` draws indices (shuffled if `shuffle=True`), fetches the examples, and stacks them into batch tensors. Passing a seeded `torch.Generator` makes the shuffling order reproducible.

**Losses and optimisers.** `nn.CrossEntropyLoss` takes raw logits of shape (N, K) and integer labels of shape (N,); it applies log-softmax itself (see [8.6](../06-loss-functions/README.md)). An optimiser is constructed with the parameters it updates; `step()` reads each `p.grad` and updates `p` in place; `zero_grad()` resets the gradients (to `None` by default in PyTorch 2.x).

## Build it

The reusable pieces are in [`src/torch_essentials.py`](src/torch_essentials.py).

```python
import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)                    # the book's numbers are reproduced single-threaded

torch.manual_seed(0)
```

### Step 1: tensors, dtypes, views

```python
a = np.array([1.0, 2.0, 3.0])
t_shared = torch.from_numpy(a)       # shares memory, dtype float64
t_copy = torch.tensor(a)             # copies
a[0] = 100.0
print(t_shared.dtype, t_shared[0].item(), t_copy[0].item())
print(torch.tensor([1.0, 2.0]).dtype, torch.tensor([1, 2]).dtype)

m = torch.arange(6).reshape(2, 3)
v = m.T                              # a view: same memory, different strides
v[0, 1] = -1
print(m)
print("m contiguous:", m.is_contiguous(), " m.T contiguous:", v.is_contiguous())
```

Expected output:

```text
torch.float64 100.0 1.0
torch.float32 torch.int64
tensor([[ 0,  1,  2],
        [-1,  4,  5]])
m contiguous: True  m.T contiguous: False
```

Writing to `v[0, 1]` changed `m[1, 0]`: the transpose is a view.

### Step 2: broadcasting, the useful kind and the dangerous kind

```python
logits = torch.zeros(4, 3)
bias = torch.tensor([1.0, 2.0, 3.0])
print((logits + bias).shape)                     # (4, 3) + (3,): bias added to every row

pred = torch.tensor([[1.0], [2.0], [3.0]])       # shape (3, 1), e.g. a regression head
target = torch.tensor([1.0, 2.0, 3.0])           # shape (3,)
print("pred - target has shape", tuple((pred - target).shape))
print("wrong MSE:", ((pred - target) ** 2).mean().item(),
      " right MSE:", ((pred.squeeze(1) - target) ** 2).mean().item())
```

Expected output:

```text
torch.Size([4, 3])
pred - target has shape (3, 3)
wrong MSE: 1.3333333730697632  right MSE: 0.0
```

(The value is printed in float32, hence the trailing digits.) A perfect prediction scores a positive MSE because (3, 1) − (3,) broadcasts to a 3 × 3 table of every prediction minus every target. `nn.MSELoss` warns about this; your own formulas will not.

### Step 3: autograd, `no_grad` and `detach`

```python
w = torch.tensor([1.0, -2.0], requires_grad=True)
x = torch.tensor([3.0, 0.5])
y = (w * x).sum() ** 2               # (3 - 1)^2 = 4
print("y =", y.item(), " grad_fn:", type(y.grad_fn).__name__, " leaf:", w.is_leaf, y.is_leaf)
y.backward()
print("dy/dw =", w.grad)             # 2 (w.x) x = 2 * 2 * [3, 0.5]

with torch.no_grad():
    z = w * 2
print("recorded under no_grad?", z.requires_grad)
print("detach keeps the data, drops the graph:", w.detach().requires_grad)
```

Expected output:

```text
y = 4.0  grad_fn: PowBackward0  leaf: True False
dy/dw = tensor([12.,  2.])
recorded under no_grad? False
detach keeps the data, drops the graph: False
```

### Step 4: a training loop with raw tensors

Before using any building blocks, train a 64 → 64 → 10 network on the digits with nothing but tensors and autograd. We create the weights by hand, compute the loss by hand (log-softmax and the mean negative log-likelihood), and update under `no_grad`.

```python
from torch_essentials import digits_split, ArrayDataset, make_loaders, MLP, train_one_epoch, evaluate, fit

X_tr, X_te, y_tr, y_te = digits_split()
Xtr_t, ytr_t = torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr)
Xte_t, yte_t = torch.tensor(X_te, dtype=torch.float32), torch.tensor(y_te)

torch.manual_seed(0)
W1 = (torch.randn(64, 64) / 8).requires_grad_()
b1 = torch.zeros(64, requires_grad=True)
W2 = (torch.randn(64, 10) / 8).requires_grad_()
b2 = torch.zeros(10, requires_grad=True)
raw_params = [W1, b1, W2, b2]
init_copy = [p.detach().clone() for p in raw_params]      # kept for the comparison in "Use it"

def raw_forward(X):
    return torch.relu(X @ W1 + b1) @ W2 + b2

def raw_loss(logits, y):
    log_probs = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    return -log_probs[torch.arange(len(y)), y].mean()

g = torch.Generator().manual_seed(0)
for epoch in range(10):
    perm = torch.randperm(len(ytr_t), generator=g)
    for start in range(0, len(perm), 64):
        idx = perm[start:start + 64]
        loss = raw_loss(raw_forward(Xtr_t[idx]), ytr_t[idx])
        loss.backward()
        with torch.no_grad():
            for p in raw_params:
                p -= 0.1 * p.grad
                p.grad = None
with torch.no_grad():
    acc = (raw_forward(Xte_t).argmax(1) == yte_t).float().mean().item()
print(f"raw tensors, 10 epochs: test accuracy {acc:.3f}")
```

Expected output:

```text
raw tensors, 10 epochs: test accuracy 0.918
```

Plain SGD at learning rate 0.1 reaches about 92% in 10 epochs. Everything else in PyTorch is convenience around these lines.

### Step 5: the same model as an `nn.Module`

```python
class TwoLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(64, 64)    # registered: an attribute that is a Module
        self.out = nn.Linear(64, 10)

    def forward(self, x):
        return self.out(torch.relu(self.hidden(x)))

net = TwoLayer()
for name, p in net.named_parameters():
    print(f"{name:<14} {tuple(p.shape)}")
print("total parameters:", sum(p.numel() for p in net.parameters()))
```

Expected output:

```text
hidden.weight  (64, 64)
hidden.bias    (64,)
out.weight     (10, 64)
out.bias       (10,)
total parameters: 4810
```

Note the weight shapes: `nn.Linear(64, 10)` stores (out, in) = (10, 64) and computes x Wᵀ + b.

### Step 6: `Dataset` and `DataLoader`

```python
train_loader, test_loader = make_loaders(batch_size=64, seed=0)
xb, yb = next(iter(train_loader))
print("batch:", tuple(xb.shape), xb.dtype, tuple(yb.shape), yb.dtype)
print("batches per epoch:", len(train_loader), " training examples:", len(train_loader.dataset))
```

Expected output:

```text
batch: (64, 64) torch.float32 (64,) torch.int64
batches per epoch: 22  training examples: 1347
```

The last of the 22 batches has 1347 − 21·64 = 3 examples; pass `drop_last=True` to skip it. Creating this iterator consumed one permutation from the loader's random generator, so the shuffles in the next step continue from there.

### Step 7: the standard loop

`train_one_epoch`, `evaluate` and `fit` in `src/` are the five-line loop plus bookkeeping. We add momentum to SGD here (it is explained in [8.8](../08-optimizers/README.md)); it trains faster than the plain SGD of Step 4. Read them once: `evaluate` switches to `model.eval()` and runs under `torch.no_grad()`, and `train_one_epoch` switches back with `model.train()`.

```python
torch.manual_seed(0)
model = MLP([64, 64, 10])
optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
history = fit(model, train_loader, test_loader, optimizer, epochs=10)
for row in history[::3]:
    print(f"epoch {row['epoch']:>2}: train loss {row['train_loss']:.4f}, "
          f"test loss {row['test_loss']:.4f}, test accuracy {row['test_acc']:.3f}")
```

Expected output:

```text
epoch  1: train loss 1.9967, test loss 1.1586, test accuracy 0.687
epoch  4: train loss 0.1794, test loss 0.1616, test accuracy 0.956
epoch  7: train loss 0.1120, test loss 0.1453, test accuracy 0.964
epoch 10: train loss 0.0607, test loss 0.1220, test accuracy 0.962
```

### Step 8: save and reload

A `state_dict` maps parameter names to tensors. Save it, not the whole model object. We write to an in-memory buffer here; with a real file you would pass a path such as `"digits_mlp.pt"`.

```python
import io

buffer = io.BytesIO()
torch.save(model.state_dict(), buffer)
buffer.seek(0)
restored = MLP([64, 64, 10])
restored.load_state_dict(torch.load(buffer))
restored.eval()
with torch.no_grad():
    same = torch.equal(restored(Xte_t), model.eval()(Xte_t))
print("reloaded model gives identical outputs:", same)
```

Expected output:

```text
reloaded model gives identical outputs: True
```

### Step 9: several inputs, a wide path and a deep path

Not every model is a straight chain of layers. In a **Wide & Deep** network (Cheng et al. 2016) some inputs skip the hidden layers and go straight to the output layer (the *wide* path, a linear model that captures simple effects), while others go through an MLP (the *deep* path, which can learn curves and interactions). The two are concatenated before the last layer. The module needs nothing new: `forward` just uses two tensors, and `torch.cat` joins them along the feature axis.

Each path may receive different columns, so the `Dataset` returns a pair of inputs, `((x_wide, x_deep), y)`, and the `DataLoader` collates the nested tuple batch by batch. Our synthetic data have 27 columns. Columns 0 to 2 act linearly, columns 3 to 6 act through a sine, a product and a tanh, and the last 20 do nothing. We compare four models, all trained for 60 epochs with Adam on 600 rows and scored on 1,500 held-out rows (mean over 4 seeds):

```python
from torch.utils.data import DataLoader
from wide_deep_torch import (DeepOnly, TwoInputDataset, WideDeep, WideOnly, make_wide_deep_data, mse_on, train_two_input)

data = make_wide_deep_data(3000, seed=0)
X_all, y_all = data["X"], data["y"]
X_tr, y_tr, X_te, y_te = X_all[:600], y_all[:600], X_all[1500:], y_all[1500:]

ds = TwoInputDataset(X_tr, y_tr, wide_cols=range(3), deep_cols=range(3, 7))
(xw, xd), y0 = ds[0]
print("one item: wide", tuple(xw.shape), "deep", tuple(xd.shape), "target", tuple(y0.shape))
(bw, bd), by = next(iter(DataLoader(ds, batch_size=100)))
print("one batch: wide", tuple(bw.shape), "deep", tuple(bd.shape), "target", tuple(by.shape))

configs = [("wide only (3 columns)", range(3), range(3), lambda: WideOnly(3)),
           ("deep only (all 27 columns)", range(27), range(27), lambda: DeepOnly(27)),
           ("wide + deep, same 27 inputs", range(27), range(27), lambda: WideDeep(27, 27)),
           ("wide + deep, two inputs (3 + 4)", range(3), range(3, 7), lambda: WideDeep(3, 4))]
for name, wide_cols, deep_cols, make_model in configs:
    errors = []
    for seed in range(4):
        torch.manual_seed(seed)
        loader = DataLoader(TwoInputDataset(X_tr, y_tr, wide_cols, deep_cols), batch_size=100, shuffle=True,
                            generator=torch.Generator().manual_seed(seed))
        model = train_two_input(make_model(), loader, epochs=60)
        errors.append(mse_on(model, TwoInputDataset(X_te, y_te, wide_cols, deep_cols)))
    print(f"{name:34s} test MSE {np.mean(errors):.3f} ± {np.std(errors):.3f}")
```

Expected output:

```text
one item: wide (3,) deep (4,) target ()
one batch: wide (100, 3) deep (100, 4) target (100,)
wide only (3 columns)              test MSE 5.222 ± 0.002
deep only (all 27 columns)         test MSE 3.059 ± 0.034
wide + deep, same 27 inputs        test MSE 2.950 ± 0.194
wide + deep, two inputs (3 + 4)    test MSE 0.232 ± 0.032
```

The noise in the labels has variance 0.09, so 0.23 is close to the floor. The linear model cannot follow the curves (5.2). Sending *all* 27 columns to the deep path, with or without the wide skip, leaves the network to find the seven useful columns among 20 noise columns in 600 rows, and it overfits (about 3). The gain comes from the **two inputs**: sending each path only the columns it should use, a piece of domain knowledge, cuts the error by more than ten times. A wide path on its own does not make a network better; the architecture pays when you know which inputs belong where.

### Step 10: several outputs, with a weighted loss

A network can also have several **heads**: output layers that share the hidden layers (the *trunk*) but predict different things. The training loss is a weighted sum of one loss per head, and `backward` is called once on that sum:

```text
loss = w_main · L_main + w_aux · L_aux          for example 0.9 · MSE(main head) + 0.1 · MSE(auxiliary head)
```

By the linearity of the gradient, ∂loss/∂θ = w_main · ∂L_main/∂θ + w_aux · ∂L_aux/∂θ, so the trunk's weights receive a blend of both heads' gradients, in proportion to the weights. Two uses follow. An **auxiliary head** adds a second task whose only job is to shape the trunk (a regularizer). **Multitask learning** keeps both outputs because you want both. Both rest on the same hope: a representation useful for two related tasks is less likely to fit the noise of either. Try it on regression with an auxiliary regression head (a second noisy measurement of the same signal) and on a classification head (a binary label derived from the signal), 100 labelled main rows, 8 seeds:

```python
import torch.nn.functional as F
from wide_deep_torch import MultiHeadNet, train_heads, weighted_loss

noisy = make_wide_deep_data(4000, seed=0, n_noise=5, label_noise=0.5)
X_h = torch.tensor(noisy["X"], dtype=torch.float32)
y_h, y_aux, label = (torch.tensor(noisy["y"], dtype=torch.float32), torch.tensor(noisy["y_aux"], dtype=torch.float32),
                     torch.tensor(noisy["label"]))

def main_test_mse(net):
    with torch.no_grad():
        return float(F.mse_loss(net(X_h[3000:])[0], y_h[3000:]))

print("100 main labels; auxiliary labels on the same 100 rows, or on 2,000 rows")
for kind, weight in (("none", 0.0), ("reg", 0.1), ("class", 0.1)):
    for n_aux in (100, 2000):
        if kind == "none" and n_aux == 2000:
            continue
        errs = [main_test_mse(train_heads(X_h, y_h, y_aux, label, 100, n_aux, kind, weight, seed)) for seed in range(8)]
        print(f"  auxiliary head: {kind:5s} weight {weight}  aux rows {n_aux:4d}  main test MSE {np.mean(errs):.3f} ± {np.std(errs):.3f}")
```

Expected output:

```text
100 main labels; auxiliary labels on the same 100 rows, or on 2,000 rows
  auxiliary head: none  weight 0.0  aux rows  100  main test MSE 3.234 ± 0.263
  auxiliary head: reg   weight 0.1  aux rows  100  main test MSE 3.331 ± 0.366
  auxiliary head: reg   weight 0.1  aux rows 2000  main test MSE 1.640 ± 0.331
  auxiliary head: class weight 0.1  aux rows  100  main test MSE 3.296 ± 0.271
  auxiliary head: class weight 0.1  aux rows 2000  main test MSE 2.462 ± 0.306
```

When the auxiliary head sees the *same 100 rows* as the main head, it adds nothing: the extra loss carries no information the main loss lacks, and the result is within seed noise of the single-head model (the regularizing effect people hope for is not free). When the auxiliary labels exist for **2,000 rows**, the trunk learns from far more data and the main head's error falls by about half (second measurement) or a quarter (class label). That is the practical case for multitask learning: a related task with plentiful labels teaches the shared layers. Always compare with the single-head baseline, and tune the weights (0.9 and 0.1 are a starting point, not a law). The auxiliary classification head, whose target is a label cut from the same signal, helps too, though less than a second measurement of the signal itself.

### Step 11: transforms, normalization and splits for image data

Images need a little preparation before a network sees them: convert integer pixels to floats in a fixed range, subtract a mean and divide by a standard deviation, and, for training only, randomly modify each picture (**data augmentation**) so the network cannot memorize exact pixel patterns. Each of these is a small function applied inside `Dataset.__getitem__`, one image at a time. Three rules matter:

- **Normalization statistics come from the training split only.** Computing the mean and standard deviation on all the data lets test images influence the preprocessing, the same leak as in [5.5](../../05-data-science/05-feature-engineering/README.md).
- **Augmentation runs only on training items.** Validation and test items must be identical on every call, or the score is noise.
- **Splits must be reproducible.** `torch.utils.data.random_split` with a seeded `torch.Generator` returns the same partition every time.

Here are the pieces on the 8 × 8 digit images, in plain torch (the building blocks are in `src/image_pipeline.py`, about 50 lines):

```python
from sklearn.datasets import load_digits
from image_pipeline import (Compose, ImageDataset, Normalize, RandomShift, ToFloat, split_indices)

digits = load_digits()
images, labels = torch.tensor(digits.images.astype(np.int64)), digits.target
train_idx, val_idx, test_idx = split_indices(len(labels), (0.7, 0.15, 0.15), seed=0)
print("split sizes:", len(train_idx), len(val_idx), len(test_idx),
      "| same seed gives the same split:", bool((split_indices(len(labels), seed=0)[0] == train_idx).all()))

to_float = ToFloat(scale=16.0)
train_pixels = torch.stack([to_float(images[i]) for i in train_idx])         # statistics from the training split only
mean, std = float(train_pixels.mean()), float(train_pixels.std())
print(f"training pixel mean {mean:.4f}, std {std:.4f}")

normalize = Normalize(mean, std)
blank = (0.0 - mean) / std                                                   # what a zero pixel becomes after normalization
shift = RandomShift(max_shift=1, fill=blank, generator=torch.Generator().manual_seed(0))
train_ds = ImageDataset(images[train_idx], labels[train_idx], Compose([to_float, normalize]), [shift], train=True)
val_ds = ImageDataset(images[val_idx], labels[val_idx], Compose([to_float, normalize]))

stack = lambda ds: torch.stack([ds[i][0] for i in range(len(ds))])
no_aug = ImageDataset(images[train_idx], labels[train_idx], Compose([to_float, normalize]))
print(f"normalized training set: |mean| {abs(float(stack(no_aug).mean())):.4f}, std {stack(no_aug).std():.4f}")
print(f"normalized validation set: mean {stack(val_ds).mean():.4f}, std {stack(val_ds).std():.4f}  (close to 0 and 1, not exact)")

same_val = all(torch.equal(val_ds[3][0], val_ds[3][0]) for _ in range(5))
versions = {tuple(train_ds[3][0].flatten().tolist()) for _ in range(30)}
print("validation item identical on every call:", same_val, "| distinct augmented versions of one training image in 30 calls:", len(versions))
xb, yb = next(iter(DataLoader(train_ds, batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(0))))
print("batch:", tuple(xb.shape), xb.dtype, "labels", tuple(yb.shape))
```

Expected output:

```text
split sizes: 1258 270 269 | same seed gives the same split: True
training pixel mean 0.3048, std 0.3756
normalized training set: |mean| 0.0000, std 1.0000
normalized validation set: mean 0.0049, std 1.0042  (close to 0 and 1, not exact)
validation item identical on every call: True | distinct augmented versions of one training image in 30 calls: 7
batch: (32, 1, 8, 8) torch.float32 labels (32,)
```

The normalized training set has mean 0 (up to rounding) and standard deviation 1 by construction; the validation set is close but not equal, exactly as with any scaler fitted on training data. A validation image is the same every time, while one training image shows up in up to nine versions (shifts of −1, 0 or +1 pixel in each direction), so every epoch is a slightly different problem. The shift fills uncovered pixels with the value a blank pixel has after normalization, not with 0, which would be a medium-gray pixel. The batch has shape (32, 1, 8, 8): batch, channel, height, width, the layout that convolutional layers expect ([9.1](../../09-architectures/01-convolutional-networks/README.md)).

The same pipeline with `torchvision` (not installed with this book, so the block is not run) reads almost identically; the v2 transforms act on tensors and PIL images alike:

```python
# no-run  (optional: pip install torchvision)
from torchvision.transforms import v2

train_tf = v2.Compose([
    v2.ToImage(),                                   # to a tensor image with a channel axis
    v2.ToDtype(torch.float32, scale=True),          # integers to floats in [0, 1]
    v2.RandomAffine(degrees=0, translate=(0.125, 0.125)),   # shift by up to 1 pixel of 8, training only
    v2.Normalize(mean=[0.3048], std=[0.3756]),      # numbers computed on the training split
])
eval_tf = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean=[0.3048], std=[0.3756])])
```

Pass `train_tf` to the training dataset and `eval_tf` to the others, as we did with `train=True`. With several `DataLoader` workers, give each its own random seed (PyTorch seeds the workers' `torch` generators for you, but a separate generator object like our `shift` must be seeded per worker).

### Step 12: buffers, state that is not a parameter

Some tensors belong to a module but are not learned: the running mean of a batch-norm layer ([8.9](../09-normalization/README.md)), or the causal mask of a GPT attention layer ([12.7](../../12-llms/07-gpt-from-scratch/README.md)). Storing them as plain attributes (`self.mask = t`) is a bug waiting to happen, because PyTorch does not know the tensor exists. `self.register_buffer(name, t)` tells it: the buffer is absent from `parameters()` (so the optimiser never sees it), it follows `module.to(device or dtype)`, and it is saved in `state_dict()` unless you pass `persistent=False` (use that for tensors you can rebuild, such as a mask, so checkpoints stay small and independent of the context length).

`BufferDemo` in [`src/torch_buffers_devices.py`](src/torch_buffers_devices.py) has one parameter, one persistent buffer, one non-persistent buffer and one plain tensor attribute.

```python
from torch_buffers_devices import BufferDemo

demo = BufferDemo()
print("parameters:      ", [n for n, _ in demo.named_parameters()])
print("buffers:         ", [n for n, _ in demo.named_buffers()])
print("state_dict keys: ", list(demo.state_dict().keys()))
demo = demo.to(torch.float64)
print("after .to(float64):", {"weight": demo.weight.dtype, "running_mean": demo.running_mean.dtype,
                              "scratch": demo.scratch.dtype, "plain": demo.plain.dtype})
```

Expected output:

```text
parameters:       ['weight']
buffers:          ['running_mean', 'scratch']
state_dict keys:  ['weight', 'running_mean']
after .to(float64): {'weight': torch.float64, 'running_mean': torch.float64, 'scratch': torch.float64, 'plain': torch.float32}
```

Only the registered tensors were converted; the plain attribute stayed float32. The same mechanism leaves a plain mask on the CPU when you move the model to a GPU, and the first forward pass then fails with a device mismatch (next step). The non-persistent `scratch` buffer is missing from the `state_dict`, so loading a checkpoint never overwrites it.

### Step 13: device-agnostic code

PyTorch runs the same code on a CPU, an NVIDIA GPU (`cuda`) or an Apple GPU (`mps`). Pick the device once, then move the model and every batch to it:

- `model.to(device)` moves parameters and buffers **in place** and returns the model.
- `x.to(device)` **returns a new tensor**; calling it without assigning the result does nothing.
- Batches must be moved inside the loop, because the `DataLoader` produces CPU tensors.
- Inputs, weights and targets must all be on one device, or PyTorch raises an error that names the two devices.
- `.item()`, `.cpu()` and `print(tensor)` force the GPU to finish its queued work (a synchronisation point, see [1.6](../../01-cs-foundations/06-how-computers-work/README.md)); calling `.item()` on every batch can slow a GPU loop noticeably. `DataLoader(pin_memory=True)` together with `.to(device, non_blocking=True)` lets copies overlap with compute.
- The `mps` backend lacks some operations (they can fall back to the CPU if you set the environment variable `PYTORCH_ENABLE_MPS_FALLBACK=1`), and its results can differ slightly from the CPU's.

`pick_device` and `train_epoch_on` are in the same module. On a machine without an accelerator the code below picks the CPU, and the numbers are the same as on any other CPU. We also reproduce the classic device-mismatch error without a GPU, using the `meta` device (tensors with shapes and dtypes but no storage).

```python
from torch_buffers_devices import pick_device, train_epoch_on

device = pick_device()
print("device chosen:", device, "(varies by machine)")

def one_epoch(dev):
    torch.manual_seed(0)
    loader, _ = make_loaders(batch_size=64, seed=0)
    net = MLP([64, 64, 10]).to(dev)
    opt = torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.9)
    return train_epoch_on(net, loader, opt, nn.CrossEntropyLoss(), dev)

print(f"epoch loss on the picked device: {one_epoch(device):.4f} (device-dependent in the last digits)")
print(f"epoch loss on the CPU:           {one_epoch('cpu'):.4f}")

net = MLP([64, 64, 10]).to("meta")          # the model lives on one device ...
x = torch.randn(4, 64)                      # ... the batch on another
try:
    net(x)
except RuntimeError as err:
    print("mismatch raises:", type(err).__name__, "-", "meta" in str(err) and "cpu" in str(err))
x = x.to("meta")                            # the fix: assign the result of .to
print("after x = x.to(...):", tuple(net(x).shape), net(x).device)
```

Expected output:

```text
device chosen: cpu (varies by machine)
epoch loss on the picked device: 1.9896 (device-dependent in the last digits)
epoch loss on the CPU:           1.9896
mismatch raises: RuntimeError - True
after x = x.to(...): (4, 10) meta
```

The exact message differs between PyTorch versions, so the block checks that it names both devices rather than printing it.

An optional timing comparison on a machine with an NVIDIA GPU (not run here):

```python
# no-run  (needs a CUDA GPU)
import time
for dev in ["cpu", "cuda"]:
    start = time.perf_counter()
    one_epoch(dev)
    if dev == "cuda":
        torch.cuda.synchronize()            # GPU work is asynchronous: wait before reading the clock
    print(dev, f"{time.perf_counter() - start:.2f} s")
```

For a model as tiny as ours the GPU is not faster (copying and launching kernels dominate); it pays off with large matrices ([1.6](../../01-cs-foundations/06-how-computers-work/README.md)).

## Use it

Is the `nn.Module` + `DataLoader` + `optim.SGD` stack really doing what our raw loop did? Make the comparison exact: copy the raw loop's initial weights into an `nn.Module`, feed it the same batches in the same order, and use plain SGD with the same learning rate. Then compare the trained weights.

```python
torch.manual_seed(0)
twin = TwoLayer()
with torch.no_grad():                       # nn.Linear stores (out, in): transpose our (in, out)
    twin.hidden.weight.copy_(init_copy[0].T)
    twin.hidden.bias.copy_(init_copy[1])
    twin.out.weight.copy_(init_copy[2].T)
    twin.out.bias.copy_(init_copy[3])
opt = torch.optim.SGD(twin.parameters(), lr=0.1)
loss_fn = nn.CrossEntropyLoss()

g = torch.Generator().manual_seed(0)        # same seed: same permutations as the raw loop
for epoch in range(10):
    perm = torch.randperm(len(ytr_t), generator=g)
    for start in range(0, len(perm), 64):
        idx = perm[start:start + 64]
        opt.zero_grad()
        loss_fn(twin(Xtr_t[idx]), ytr_t[idx]).backward()
        opt.step()

diff = max((twin.hidden.weight.T - W1).abs().max().item(), (twin.out.weight.T - W2).abs().max().item(),
           (twin.hidden.bias - b1).abs().max().item(), (twin.out.bias - b2).abs().max().item())
print(f"largest weight difference after 10 epochs (220 steps): {diff:.1e}")
```

Expected output (float32 rounding; the exact value may vary slightly):

```text
largest weight difference after 10 epochs (220 steps): 2.4e-07
```

The two runs agree to float32 rounding (`nn.Linear` and `x @ W + b` sum their products in a slightly different order). `nn.CrossEntropyLoss` is our log-softmax loss, `optim.SGD` is `p -= lr * p.grad`, and `zero_grad` is `p.grad = None`.

## Common mistakes

- **Not zeroing gradients.** Without `optimizer.zero_grad()` each step uses the sum of all gradients so far. Training may still "work" for a while, which makes the bug hard to see.
- **Evaluating in training mode or with the graph on.** Forgetting `model.eval()` keeps dropout active and makes batch norm use batch statistics; forgetting `torch.no_grad()` stores a graph for every evaluation batch and wastes memory. Use both.
- **Accumulating the graph across steps.** `total_loss += loss` keeps every step's graph alive and grows memory each iteration. Use `loss.item()` for logging.
- **Wrong dtype or shape for the targets.** `nn.CrossEntropyLoss` wants logits (N, K) float and labels (N,) int64, not one-hot vectors and not softmax probabilities. Regression targets of shape (N,) against predictions (N, 1) broadcast to (N, N).
- **Modifying a tensor in place that autograd still needs.** `x.relu_()` or `x += 1` on a tensor saved for the backward pass raises "one of the variables needed for gradient computation has been modified by an inplace operation". Use the out-of-place version.
- **Storing a mask or running statistic as a plain attribute.** It is not in `state_dict`, does not follow `model.to(device)` or `.double()`, and fails later with a device or dtype mismatch. Use `register_buffer`.
- **Calling `x.to(device)` and discarding the result.** Tensors are not moved in place; assign `x = x.to(device)`. Moving the model, by contrast, needs no assignment.

## Summary

- Tensors carry shape, dtype (float32 weights, int64 labels) and device; `from_numpy` shares memory; transposes and slices are views.
- Autograd records the graph from tensors with `requires_grad=True`; `.backward()` accumulates into `.grad`; use `no_grad` for updates and evaluation, `detach` to cut a tensor out of the graph.
- `nn.Module` registers parameters assigned as attributes; `nn.Linear(in, out)` stores weight (out, in).
- `Dataset` returns one example; `DataLoader` batches and (with a seeded generator) reproducibly shuffles.
- The loop: `zero_grad`, forward, loss, `backward`, `step`; evaluate with `model.eval()` under `torch.no_grad()`. It matches a raw-tensor loop to float32 rounding.
- A model may take several inputs (a wide path and a deep path, each fed its own columns by a Dataset that returns a tuple) and have several heads trained on a weighted sum of losses; an auxiliary task helps the shared layers mainly when its labels are plentiful.
- `register_buffer` stores non-learned state (masks, running statistics) so it follows `.to()` and, unless `persistent=False`, is saved; `device` code picks the device once, moves the model once and every batch inside the loop, and `x.to(d)` returns a new tensor.
- Image pipelines are small functions applied per item: scale to floats, normalize with training-split statistics, augment only the training items, split with a seeded `random_split`.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Paszke, A., Gross, S., Massa, F., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. *Advances in Neural Information Processing Systems 32*. https://arxiv.org/abs/1912.01703
- Tokui, S., Oono, K., Hido, S., Clayton, J. (2015). Chainer: a next-generation open source framework for deep learning. *Workshop on Machine Learning Systems (LearningSys), NeurIPS 2015*.
- PyTorch documentation: Tensors, Autograd mechanics, `torch.utils.data`. https://pytorch.org/docs/stable/
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 10, "Building Neural Networks with PyTorch".
- Cheng, H.-T., et al. (2016). Wide & deep learning for recommender systems. *Proceedings of the 1st Workshop on Deep Learning for Recommender Systems*, 7–10. https://doi.org/10.1145/2988450.2988454
- Caruana, R. (1997). Multitask learning. *Machine Learning*, 28, 41–75. https://doi.org/10.1023/A:1007379606734
- PyTorch. Data loading and transforms: `torch.utils.data.random_split`; torchvision transforms v2. https://pytorch.org/vision/stable/transforms.html
- Raschka, S. (2024). *Build a Large Language Model (From Scratch)*. Manning. Section 3.5.3 (buffers) and Appendices A.1.3 and A.9 (devices and GPU training).
- PyTorch documentation: `torch.nn.Module.register_buffer`; CUDA semantics; MPS backend notes. https://pytorch.org/docs/stable/
